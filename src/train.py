"""Обучение детектора YOLO11 по конфигурации из configs/experiments.yaml.

Запуск: python -m src.train E1_y11s_aug [--epochs 60]
Результат: runs/<name>/weights/best.pt и строка в reports/experiments.csv (метрики на val).
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import time

import torch
import yaml
from ultralytics import YOLO

from src.common import ROOT

WEIGHTS = ROOT / "artifacts" / "weights"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--epochs", type=int)
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "configs" / "experiments.yaml").read_text())
    params = {**cfg["common"], **cfg["experiments"][args.name]}
    if args.epochs:
        params["epochs"] = args.epochs
    model_file = params.pop("model")
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    t0 = time.time()
    model = YOLO(str(WEIGHTS / model_file))
    model.train(data=str(ROOT / "data" / "yolo" / "data.yaml"), project=str(ROOT / "runs"),
                name=args.name, exist_ok=True, device=device, plots=True, verbose=False, **params)
    minutes = (time.time() - t0) / 60

    best = ROOT / "runs" / args.name / "weights" / "best.pt"
    m = YOLO(str(best)).val(data=str(ROOT / "data" / "yolo" / "data.yaml"), split="val",
                            imgsz=params["imgsz"], device=device, verbose=False, plots=False,
                            project=str(ROOT / "runs" / "_val"), name=args.name, exist_ok=True)
    bench = YOLO(str(best))
    sample = sorted((ROOT / "data" / "yolo" / "val" / "images").iterdir())[:20]
    bench.predict(str(sample[0]), imgsz=params["imgsz"], device=device, verbose=False)
    t1 = time.time()
    for p in sample:
        bench.predict(str(p), imgsz=params["imgsz"], device=device, verbose=False)
    latency_ms = (time.time() - t1) / len(sample) * 1000

    row = {"experiment": args.name, "model": model_file, "imgsz": params["imgsz"],
           "epochs_cfg": params["epochs"], "val_mAP50": round(m.box.map50, 4),
           "val_mAP50_95": round(m.box.map, 4), "val_P": round(m.box.mp, 4), "val_R": round(m.box.mr, 4),
           **{f"val_AP50_{m.names[int(c)]}": round(float(ap), 4)
              for c, ap in zip(m.box.ap_class_index, m.box.ap50)},
           "latency_ms": round(latency_ms, 1), "train_minutes": round(minutes, 1),
           "device": f"{device}/{platform.machine()}", "torch": torch.__version__}
    out = ROOT / "reports" / "experiments.csv"
    rows = []
    if out.exists():
        with out.open() as fh:
            rows = [r for r in csv.DictReader(fh) if r["experiment"] != args.name]
    rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (ROOT / "runs" / args.name / "summary.json").write_text(json.dumps({**row, "params": params}, indent=2))
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
