"""Сопоставление предсказаний с эталоном и метрики при рабочих порогах."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from src.common import CLASSES
from src.inference import iou


def match_image(preds: list[dict], gts: list[dict], iou_thr: float = 0.5, class_aware: bool = True):
    """Жадное сопоставление по убыванию confidence с ещё свободной эталонной рамкой.

    Возвращает (pairs[(pi, gi, iou)], unmatched_pred_idx, unmatched_gt_idx).
    """
    order = sorted(range(len(preds)), key=lambda i: -preds[i]["conf"])
    used, pairs, fp = set(), [], []
    for pi in order:
        best, best_iou = None, iou_thr
        for gi, g in enumerate(gts):
            if gi in used or (class_aware and g["cls"] != preds[pi]["cls"]):
                continue
            v = iou(preds[pi]["xyxy"], g["xyxy"])
            if v >= best_iou:
                best, best_iou = gi, v
        if best is None:
            fp.append(pi)
        else:
            used.add(best)
            pairs.append((pi, best, best_iou))
    fn = [gi for gi in range(len(gts)) if gi not in used]
    return pairs, fp, fn


def detection_report(preds_by_img: dict, gts_by_img: dict, thresholds: dict | None = None) -> dict:
    """thresholds: {cls: conf} - ответ учитывается, если conf >= порога его класса."""
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    ious = []
    for img, gts in gts_by_img.items():
        preds = [p for p in preds_by_img.get(img, [])
                 if thresholds is None or p["conf"] >= thresholds[p["cls"]]]
        pairs, fps, fns = match_image(preds, gts)
        for pi, gi, v in pairs:
            tp[gts[gi]["cls"]] += 1
            ious.append(v)
        for pi in fps:
            fp[preds[pi]["cls"]] += 1
        for gi in fns:
            fn[gts[gi]["cls"]] += 1
    per = {}
    for c in CLASSES:
        p = tp[c] / (tp[c] + fp[c]) if tp[c] + fp[c] else 0.0
        r = tp[c] / (tp[c] + fn[c]) if tp[c] + fn[c] else 0.0
        f1 = 2 * tp[c] / (2 * tp[c] + fp[c] + fn[c]) if tp[c] + fp[c] + fn[c] else 0.0
        per[c] = {"tp": tp[c], "fp": fp[c], "fn": fn[c], "precision": p, "recall": r, "f1": f1}
    T, F, N = sum(tp.values()), sum(fp.values()), sum(fn.values())
    return {"per_class": per,
            "precision": T / (T + F) if T + F else 0.0, "recall": T / (T + N) if T + N else 0.0,
            "macro_f1_detection": float(np.mean([per[c]["f1"] for c in CLASSES])),
            "mean_iou_tp": float(np.mean(ious)) if ious else 0.0,
            "median_iou_tp": float(np.median(ious)) if ious else 0.0,
            "n_tp": T, "n_fp": F, "n_fn": N}


def classification_report(preds_by_img: dict, gts_by_img: dict, thresholds: dict) -> dict:
    """Тип дефекта на парах, сопоставленных без учёта класса (IoU>=0.5)."""
    labels = list(CLASSES)
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for img, gts in gts_by_img.items():
        preds = [p for p in preds_by_img.get(img, []) if p["conf"] >= thresholds[p["cls"]]]
        pairs, _, _ = match_image(preds, gts, class_aware=False)
        for pi, gi, _ in pairs:
            cm[labels.index(gts[gi]["cls"]), labels.index(preds[pi]["cls"])] += 1
    f1s = []
    for k in range(len(labels)):
        tp, fp, fn = cm[k, k], cm[:, k].sum() - cm[k, k], cm[k, :].sum() - cm[k, k]
        if tp + fp + fn:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    return {"labels": labels, "confusion_rows_true_cols_pred": cm.tolist(),
            "macro_f1_on_matched": float(np.mean(f1s)) if f1s else 0.0,
            "n_pairs": int(cm.sum()), "accuracy_on_matched": float(np.trace(cm) / cm.sum()) if cm.sum() else 0.0}


def select_thresholds(preds_by_img: dict, gts_by_img: dict, target_recall: float = 0.95,
                      grid=None, min_low: float = 0.05, min_objects: int = 5) -> dict:
    """Верхний порог - максимум F1 класса; нижний - наибольший порог <= верхнего с полнотой >= цели.

    Классы, у которых в выборке меньше min_objects объектов, получают общий порог по всем классам.
    """
    grid = grid if grid is not None else np.round(np.arange(0.05, 0.91, 0.01), 2)
    n_obj = defaultdict(int)
    for gts in gts_by_img.values():
        for g in gts:
            n_obj[g["cls"]] += 1
    high, low, info = {}, {}, {}
    for c in CLASSES + ("_all",):
        curve = []
        for t in grid:
            thr = {k: (t if c in (k, "_all") else 2.0) for k in CLASSES}
            rep = detection_report(preds_by_img, gts_by_img, thr)
            if c == "_all":
                tp, fp, fn = rep["n_tp"], rep["n_fp"], rep["n_fn"]
                r = {"f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
                     "recall": rep["recall"], "precision": rep["precision"]}
            else:
                r = rep["per_class"][c]
            curve.append((float(t), r["f1"], r["recall"], r["precision"]))
        # На плато максимума F1 берём середину: порог на краю плато хрупок на новых данных.
        f1_best = max(x[1] for x in curve)
        plateau = [x for x in curve if x[1] >= f1_best - 1e-9]
        t_hi, f1_hi, r_hi, p_hi = plateau[len(plateau) // 2]
        ok = [x for x in curve if x[0] <= t_hi and x[2] >= target_recall]
        if ok:
            t_lo, reached = max(ok, key=lambda x: x[0])[0], True
        else:
            # Цель недостижима: самый высокий порог, на котором ещё достигается максимальная полнота,
            # чтобы не множить рамки "Проверить" без выигрыша в полноте.
            below = [x for x in curve if x[0] <= t_hi]
            r_max = max(x[2] for x in below)
            t_lo, reached = max(x[0] for x in below if x[2] >= r_max), False
        t_lo = max(min(t_lo, t_hi), min_low)
        rec_lo = next(x[2] for x in curve if x[0] == t_lo) if t_lo in [x[0] for x in curve] else None
        high[c], low[c] = t_hi, t_lo
        info[c] = {"f1_at_high": f1_hi, "recall_at_high": r_hi, "precision_at_high": p_hi,
                   "recall_at_low": rec_lo, "target_recall_reached": reached,
                   "val_objects": n_obj[c] if c != "_all" else sum(n_obj.values())}
    for c in CLASSES:
        info[c]["shared_threshold"] = n_obj[c] < min_objects
        if info[c]["shared_threshold"]:
            high[c], low[c] = high["_all"], low["_all"]
    high.pop("_all")
    low.pop("_all")
    return {"high": high, "low": low, "info": info, "target_recall": target_recall,
            "min_objects_for_own_threshold": min_objects}
