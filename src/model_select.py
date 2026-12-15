"""Выбор детектора на val с учётом шума малой выборки (парный бутстреп по кадрам).

Запуск: python -m src.model_select
Правило (зафиксировано до открытия test):
  1. Лидер - максимум mAP50-95 на val (точечная оценка).
  2. Модель считается неотличимой от лидера, если лидер лучше неё менее чем в 80% бутстреп-выборок.
  3. Среди лидера и неотличимых от него выбираем модель с наименьшей задержкой.
Результат: reports/model_selection.json, artifacts/weights/detector_best.pt
"""
from __future__ import annotations

import csv
import json
import shutil

import numpy as np

from src.common import CLASSES, ROOT
from src.evaluate import load_split, predict
from src.inference import iou

IOUS = np.round(np.arange(0.5, 0.96, 0.05), 2)
N_BOOT = 1000
WIN_PROB = 0.80


def per_image_records(preds: list[dict], gts: list[dict]) -> dict:
    """{cls: (conf[], tp[n_pred, n_iou], n_gt)} - жадное сопоставление COCO внутри кадра."""
    out = {}
    for c in CLASSES:
        p = sorted([x for x in preds if x["cls"] == c], key=lambda x: -x["conf"])
        g = [x for x in gts if x["cls"] == c]
        tp = np.zeros((len(p), len(IOUS)), dtype=bool)
        for k, t in enumerate(IOUS):
            used = set()
            for i, pp in enumerate(p):
                best, best_v = None, t
                for j, gg in enumerate(g):
                    if j in used:
                        continue
                    v = iou(pp["xyxy"], gg["xyxy"])
                    if v >= best_v:
                        best, best_v = j, v
                if best is not None:
                    used.add(best)
                    tp[i, k] = True
        out[c] = (np.array([x["conf"] for x in p]), tp, len(g))
    return out


def ap101(tp: np.ndarray, conf: np.ndarray, n_gt: int) -> np.ndarray:
    """AP по 101 точке полноты (COCO) для каждого порога IoU."""
    if n_gt == 0:
        return np.full(len(IOUS), np.nan)
    if len(conf) == 0:
        return np.zeros(len(IOUS))
    order = np.argsort(-conf, kind="stable")
    tp = tp[order]
    ctp = np.cumsum(tp, 0)
    cfp = np.cumsum(~tp, 0)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1)
    prec = np.maximum.accumulate(prec[::-1], 0)[::-1]
    grid = np.linspace(0, 1, 101)
    out = np.zeros(len(IOUS))
    for k in range(len(IOUS)):
        idx = np.searchsorted(rec[:, k], grid, side="left")
        out[k] = np.where(idx < len(rec), prec[np.minimum(idx, len(rec) - 1), k], 0).mean()
    return out


def map5095(records: list[dict]) -> float:
    aps = []
    for c in CLASSES:
        conf = np.concatenate([r[c][0] for r in records])
        tp = np.concatenate([r[c][1] for r in records]) if len(conf) else np.zeros((0, len(IOUS)), bool)
        n_gt = sum(r[c][2] for r in records)
        a = ap101(tp, conf, n_gt)
        if not np.isnan(a).all():
            aps.append(a.mean())
    return float(np.mean(aps)) if aps else 0.0


def main() -> None:
    with (ROOT / "reports" / "experiments.csv").open() as fh:
        exps = {r["experiment"]: r for r in csv.DictReader(fh)}
    ids, gts, man = load_split("val")
    recs = {}
    for name in exps:
        w = ROOT / "runs" / name / "weights" / "best.pt"
        preds = predict(w, ids, man, conf=0.001)
        recs[name] = [per_image_records(preds[i], gts[i]) for i in ids]

    rng = np.random.default_rng(42)
    samples = [rng.integers(0, len(ids), len(ids)) for _ in range(N_BOOT)]
    boot = {n: np.array([map5095([r[k] for k in s]) for s in samples]) for n, r in recs.items()}
    point = {n: map5095(r) for n, r in recs.items()}

    leader = max(point, key=point.get)
    win = {n: float((boot[leader] > boot[n]).mean()) for n in boot if n != leader}
    tied = [leader] + [n for n, p in win.items() if p < WIN_PROB]
    chosen = min(tied, key=lambda n: float(exps[n]["latency_ms"]))

    report = {"rule": __doc__.split("Правило")[1].split("Результат")[0].strip(),
              "n_boot": N_BOOT, "val_images": len(ids),
              "models": {n: {"val_mAP50_95_point": point[n],
                             "val_mAP50_95_ci95": [float(np.percentile(boot[n], 2.5)),
                                                   float(np.percentile(boot[n], 97.5))],
                             "ultralytics_val_mAP50_95": float(exps[n]["val_mAP50_95"]),
                             "latency_ms": float(exps[n]["latency_ms"]),
                             "p_leader_better": win.get(n)} for n in boot},
              "leader": leader, "tied_with_leader": tied, "chosen": chosen}
    (ROOT / "reports" / "model_selection.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    shutil.copy(ROOT / "runs" / chosen / "weights" / "best.pt", ROOT / "artifacts" / "weights" / "detector_best.pt")
    print(json.dumps({k: report[k] for k in ("leader", "tied_with_leader", "chosen")}, indent=2))
    for n, m in report["models"].items():
        print(f"{n:16s} {m['val_mAP50_95_point']:.3f} CI[{m['val_mAP50_95_ci95'][0]:.3f}, "
              f"{m['val_mAP50_95_ci95'][1]:.3f}] P(leader>this)={m['p_leader_better']} lat={m['latency_ms']}")


if __name__ == "__main__":
    main()
