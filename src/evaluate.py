"""Подбор порогов на val и итоговая оценка на test.

python -m src.evaluate tune  --weights artifacts/weights/detector_best.pt   # только val
python -m src.evaluate test  --weights artifacts/weights/detector_best.pt   # test, после фиксации
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image
from ultralytics import YOLO

from src.common import CLASSES, RAW, ROOT, SEVERITIES
from src.inference import Thresholds, postprocess
from src.metrics import classification_report, detection_report, match_image, select_thresholds
from src.severity import (CLASS_DEFAULT, SeverityClassifier, crop_with_context, load_rule_params,
                          macro_f1, rule_severity)

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
REPORTS = ROOT / "reports"
WEIGHTS = ROOT / "artifacts" / "weights"


def load_split(split: str):
    ann = json.loads((ROOT / "data" / "labels" / "annotations.json").read_text())
    man = pd.read_csv(ROOT / "data" / "manifest.csv").set_index("image_id")
    ids = (ROOT / "data" / "splits" / f"{split}.txt").read_text().split()
    gts = {i: [{"cls": b["cls"], "xyxy": b["xyxy"], "severity": b.get("severity")}
               for b in ann[i]["boxes"]] for i in ids}
    return ids, gts, man


def predict(weights: Path, ids: list[str], man, imgsz: int = 640, conf: float = 0.01) -> dict:
    model = YOLO(str(weights))
    out = {}
    for i in ids:
        r = model.predict(str(RAW / man.loc[i, "file"]), imgsz=imgsz, conf=conf, iou=0.5,
                          device=DEVICE, verbose=False)[0]
        out[i] = [{"cls": model.names[int(c)], "conf": float(s), "xyxy": [float(v) for v in b]}
                  for b, s, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(),
                                     r.boxes.cls.cpu().numpy())]
    return out


def severity_eval(preds, gts, man, thr: dict, clf: SeverityClassifier | None, rules) -> dict:
    """Критичность на верно найденных объектах с известным уровнем + сквозная полнота high."""
    res = {"rules": ([], []), "class_default": ([], []), "classifier": ([], [])}
    abstain = 0
    high_total = sum(1 for g in gts.values() for b in g if b["severity"] == "high")
    high_found = defaultdict(int)
    cache = {}
    for i, g in gts.items():
        ps = [p for p in preds.get(i, []) if p["conf"] >= thr[p["cls"]]]
        pairs, _, _ = match_image(ps, g)
        if not pairs:
            continue
        img = cache.setdefault(i, Image.open(RAW / man.loc[i, "file"]).convert("RGB"))
        for pi, gi, _ in pairs:
            y = g[gi]["severity"]
            if y not in SEVERITIES:
                continue
            crop = crop_with_context(img, ps[pi]["xyxy"])
            cands = {"rules": rule_severity(ps[pi]["cls"], crop, rules)[0],
                     "class_default": CLASS_DEFAULT[ps[pi]["cls"]]}
            if clf is not None:
                lvl, _ = clf.predict(ps[pi]["cls"], crop)
                abstain += lvl is None
                cands["classifier"] = lvl
            for k, v in cands.items():
                res[k][0].append(y)
                res[k][1].append(v)
                if y == "high" and v == "high":
                    high_found[k] += 1
    out = {}
    for k, (yt, yp) in res.items():
        if not yt:
            continue
        cm = [[sum(1 for a, b in zip(yt, yp) if a == t and b == p) for p in SEVERITIES] for t in SEVERITIES]
        out[k] = {"n": len(yt), "macro_f1": macro_f1(yt, yp, SEVERITIES),
                  "accuracy": float(np.mean([a == b for a, b in zip(yt, yp)])),
                  "high_recall_end_to_end": high_found[k] / high_total if high_total else None,
                  "confusion_rows_true_cols_pred": cm}
    out["high_total_gt"] = high_total
    out["classifier_abstained"] = abstain
    return out


def tune(weights: Path, imgsz: int) -> None:
    ids, gts, man = load_split("val")
    preds = predict(weights, ids, man, imgsz)
    sel = select_thresholds(preds, gts)
    rules = load_rule_params(WEIGHTS / "severity_rules.json")
    clf_path = WEIGHTS / "severity_effnet_b0.pt"
    clf = SeverityClassifier(clf_path, DEVICE) if clf_path.exists() else None
    sev = severity_eval(preds, gts, man, sel["high"], clf, rules)
    choice = "rules"
    if "classifier" in sev and sev["classifier"]["macro_f1"] > sev["rules"]["macro_f1"] and \
            (sev["classifier"]["high_recall_end_to_end"] or 0) >= (sev["rules"]["high_recall_end_to_end"] or 0):
        choice = "classifier"
    cfg = {"high": sel["high"], "low": sel["low"], "severity": choice, "imgsz": imgsz,
           "weights": weights.name, "tuned_on": "val"}
    (ROOT / "configs" / "thresholds.json").write_text(json.dumps(cfg, indent=2))
    report = {"thresholds": sel, "severity_val": sev, "severity_choice": choice,
              "val_at_high": detection_report(preds, gts, sel["high"]),
              "val_at_low": detection_report(preds, gts, sel["low"])}
    (REPORTS / "tuning_val.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    (REPORTS / "preds_val.json").write_text(json.dumps(preds))
    print(json.dumps({"high": sel["high"], "low": sel["low"], "severity": choice,
                      "sev_rules": sev.get("rules", {}).get("macro_f1"),
                      "sev_clf": sev.get("classifier", {}).get("macro_f1")}, indent=2))


def make_subset(name: str, ids: list[str], man, transform=None) -> Path:
    """Временный YOLO-датасет из части test (символические ссылки или искажённые копии)."""
    base = ROOT / "data" / "eval_sets" / name
    if base.exists():
        shutil.rmtree(base)
    (base / "images").mkdir(parents=True)
    (base / "labels").mkdir(parents=True)
    for i in ids:
        src_lbl = ROOT / "data" / "yolo" / "test" / "labels" / f"{i}.txt"
        if transform is None:
            (base / "images" / f"{i}.jpg").symlink_to(RAW / man.loc[i, "file"])
            shutil.copy(src_lbl, base / "labels" / f"{i}.txt")
        else:
            img = cv2.imread(str(RAW / man.loc[i, "file"]))
            lines = [l.split() for l in src_lbl.read_text().splitlines() if l.strip()]
            img2, lines2 = transform(img, lines)
            cv2.imwrite(str(base / "images" / f"{i}.jpg"), img2, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (base / "labels" / f"{i}.txt").write_text("".join(" ".join(l) + "\n" for l in lines2))
    yml = base / "data.yaml"
    yml.write_text(yaml.safe_dump({"path": str(base), "train": "images", "val": "images",
                                   "names": {k: c for k, c in enumerate(CLASSES)}}))
    return yml


def ap_on(weights: Path, yml: Path, imgsz: int) -> dict:
    m = YOLO(str(weights)).val(data=str(yml), split="val", imgsz=imgsz, device=DEVICE, verbose=False,
                               plots=False, project=str(ROOT / "runs" / "_eval"), name=yml.parent.name,
                               exist_ok=True)
    per = {CLASSES[c]: {"AP50": float(m.box.ap50[k]), "AP50_95": float(m.box.ap[k])}
           for k, c in enumerate(m.box.ap_class_index)}
    return {"mAP50": float(m.box.map50), "mAP50_95": float(m.box.map), "per_class": per}


def _rotate(deg: float):
    def f(img, lines):
        h, w = img.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), deg, 1.0)
        out = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        res = []
        for c, cx, cy, bw, bh in lines:
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            pts = np.array([[cx - bw / 2, cy - bh / 2], [cx + bw / 2, cy - bh / 2],
                            [cx + bw / 2, cy + bh / 2], [cx - bw / 2, cy + bh / 2]])
            pts = np.c_[pts, np.ones(4)] @ M.T
            x1, y1 = np.clip(pts.min(0), 0, [w, h])
            x2, y2 = np.clip(pts.max(0), 0, [w, h])
            if x2 - x1 > 2 and y2 - y1 > 2:
                res.append([c, f"{(x1 + x2) / 2 / w:.6f}", f"{(y1 + y2) / 2 / h:.6f}",
                            f"{(x2 - x1) / w:.6f}", f"{(y2 - y1) / h:.6f}"])
        return out, res
    return f


def _pix(fn):
    return lambda img, lines: (fn(img), lines)


CORRUPTIONS = {
    "dark_x0.5": _pix(lambda im: np.clip(im * 0.5, 0, 255).astype(np.uint8)),
    "bright_x1.6": _pix(lambda im: np.clip(im * 1.6, 0, 255).astype(np.uint8)),
    "low_contrast": _pix(lambda im: np.clip((im - 128.0) * 0.5 + 128, 0, 255).astype(np.uint8)),
    "blur_k9": _pix(lambda im: cv2.GaussianBlur(im, (9, 9), 0)),
    "jpeg_q15": _pix(lambda im: cv2.imdecode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 15])[1], 1)),
    "noise_s20": _pix(lambda im: np.clip(im + np.random.default_rng(42).normal(0, 20, im.shape), 0, 255).astype(np.uint8)),
    "lowres_x0.25": _pix(lambda im: cv2.resize(cv2.resize(im, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA),
                                               (im.shape[1], im.shape[0]), interpolation=cv2.INTER_LINEAR)),
    "rotate_20": _rotate(20),
    "warm_cast": _pix(lambda im: np.clip(im * np.array([0.8, 1.0, 1.2]), 0, 255).astype(np.uint8)),
}


def test(weights: Path, imgsz: int) -> None:
    cfg = json.loads((ROOT / "configs" / "thresholds.json").read_text())
    thr = Thresholds(high=cfg["high"], low=cfg["low"])
    ids, gts, man = load_split("test")
    preds = predict(weights, ids, man, imgsz)
    (REPORTS / "preds_test.json").write_text(json.dumps(preds))

    full = ap_on(weights, ROOT / "data" / "yolo" / "data_test.yaml", imgsz)
    from src.model_select import map5095, per_image_records
    recs = [per_image_records(preds[i], gts[i]) for i in ids]
    rng = np.random.default_rng(42)
    boot = [map5095([recs[k] for k in rng.integers(0, len(ids), len(ids))]) for _ in range(1000)]
    full["coco_style_mAP50_95"] = map5095(recs)
    full["coco_style_mAP50_95_ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    det_hi = detection_report(preds, gts, thr.high)
    det_lo = detection_report(preds, gts, thr.low)
    cls_rep = classification_report(preds, gts, thr.high)
    rules = load_rule_params(WEIGHTS / "severity_rules.json")
    clf_path = WEIGHTS / "severity_effnet_b0.pt"
    clf = SeverityClassifier(clf_path, DEVICE) if clf_path.exists() else None
    sev = severity_eval(preds, gts, man, thr.high, clf, rules)

    # Срезы: источник/сцена. Сессия DJI в test не встречалась в train (новая опора, свет и фон).
    assign = pd.read_csv(ROOT / "data" / "splits" / "assignment.csv").set_index("image_id")
    slices, clean_slices = {}, {}
    for src, part in assign.loc[ids].groupby("source"):
        sub = list(part.index)
        if sum(len(gts[i]) for i in sub) == 0:
            fp = [sum(p["conf"] >= thr.high[p["cls"]] for p in preds[i]) for i in sub]
            review = [sum(thr.low[p["cls"]] <= p["conf"] < thr.high[p["cls"]] for p in preds[i]) for i in sub]
            clean_slices[src] = {"images": len(sub), "fp_confirmed_per_image": float(np.mean(fp)),
                                 "images_with_confirmed_fp": int(sum(f > 0 for f in fp)),
                                 "review_boxes_per_image": float(np.mean(review))}
            continue
        s_ap = ap_on(weights, make_subset(f"slice_{src}", sub, man), imgsz)
        s_det = detection_report({i: preds[i] for i in sub}, {i: gts[i] for i in sub}, thr.high)
        slices[src] = {"images": len(sub), "objects": sum(len(gts[i]) for i in sub), **s_ap,
                       "precision": s_det["precision"], "recall": s_det["recall"],
                       "macro_f1_detection": s_det["macro_f1_detection"]}

    robust = {"clean": {"mAP50": full["mAP50"], "mAP50_95": full["mAP50_95"]}}
    for name, fn in CORRUPTIONS.items():
        r = ap_on(weights, make_subset(f"corrupt_{name}", ids, man, fn), imgsz)
        robust[name] = {"mAP50": r["mAP50"], "mAP50_95": r["mAP50_95"],
                        "drop_mAP50_pct": 100 * (r["mAP50"] - full["mAP50"]) / max(full["mAP50"], 1e-9)}

    # Бенчмарк полного конвейера (детектор + пороги + критичность) на кадр.
    import time
    from src.inference import DefectAnalyzer
    an = DefectAnalyzer(weights, imgsz=imgsz)
    imgs = [Image.open(RAW / man.loc[i, "file"]).convert("RGB") for i in ids[:30]]
    an.analyze(imgs[0])
    t0 = time.time()
    for im in imgs:
        an.analyze(im)
    latency = (time.time() - t0) / len(imgs) * 1000

    n_obj = defaultdict(int)
    for g in gts.values():
        for b in g:
            n_obj[b["cls"]] += 1
    report = {"weights": weights.name, "imgsz": imgsz, "device": DEVICE, "test_images": len(ids),
              "test_objects_per_class": dict(n_obj), "clean_images": sum(1 for g in gts.values() if not g),
              "ap": full, "at_high_threshold": det_hi, "at_low_threshold": det_lo,
              "type_classification": cls_rep, "severity": sev, "severity_mode_used": cfg["severity"],
              "slices": slices, "clean_slices": clean_slices, "robustness": robust, "pipeline_latency_ms": latency,
              "thresholds": cfg}
    (REPORTS / "metrics_test.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({"mAP50": full["mAP50"], "mAP50_95": full["mAP50_95"],
                      "macro_f1_det": det_hi["macro_f1_detection"], "P": det_hi["precision"],
                      "R": det_hi["recall"], "mean_iou": det_hi["mean_iou_tp"],
                      "type_macro_f1": cls_rep["macro_f1_on_matched"], "latency_ms": latency}, indent=2))


def test_all(imgsz: int) -> None:
    """mAP всех экспериментов на test - только для анализа, выбор модели сделан на val раньше."""
    out = {}
    for run in sorted((ROOT / "runs").glob("E*_*/weights/best.pt")):
        name = run.parent.parent.name
        r = ap_on(run, ROOT / "data" / "yolo" / "data_test.yaml", imgsz)
        out[name] = {"test_mAP50": r["mAP50"], "test_mAP50_95": r["mAP50_95"],
                     **{f"test_AP50_{c}": v["AP50"] for c, v in r["per_class"].items()}}
    (REPORTS / "experiments_test.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tune", "test", "test_all"])
    ap.add_argument("--weights", default=str(WEIGHTS / "detector_best.pt"))
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()
    REPORTS.mkdir(exist_ok=True)
    dt = ROOT / "data" / "yolo" / "data_test.yaml"
    d = yaml.safe_load((ROOT / "data" / "yolo" / "data.yaml").read_text())
    dt.write_text(yaml.safe_dump({**d, "val": d["test"]}))
    if a.mode == "test_all":
        test_all(a.imgsz)
    else:
        (tune if a.mode == "tune" else test)(Path(a.weights), a.imgsz)


if __name__ == "__main__":
    main()
