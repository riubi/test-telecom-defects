"""Групповое стратифицированное разбиение train/val/test и экспорт в формат YOLO.

Связанные кадры (одна съёмка DJI, варианты одного оригинала Roboflow, почти дубли по pHash)
всегда попадают в одну выборку. Запуск: python -m src.split
"""
from __future__ import annotations

import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

from src.common import CLASSES, RAW, ROOT

SEED = 42
RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}
YOLO_DIR = ROOT / "data" / "yolo"
SPLIT_DIR = ROOT / "data" / "splits"
LABELS = ROOT / "data" / "labels" / "annotations.json"


def group_profiles(df: pd.DataFrame, ann: dict) -> dict[str, Counter]:
    prof: dict[str, Counter] = {}
    for row in df.itertuples():
        c = prof.setdefault(row.group, Counter())
        c["_images"] += 1
        boxes = ann[row.image_id]["boxes"]
        if not boxes:
            c["_clean"] += 1
        for cls in {b["cls"] for b in boxes}:
            c[cls] += 1
    return prof


def assign(prof: dict[str, Counter], forced: dict[str, str]) -> dict[str, str]:
    keys = list(CLASSES) + ["_clean", "_images"]
    total = Counter()
    for c in prof.values():
        total.update(c)
    target = {s: {k: total[k] * r for k in keys} for s, r in RATIOS.items()}
    have = {s: Counter() for s in RATIOS}
    out: dict[str, str] = {}
    for g, s in forced.items():
        out[g] = s
        have[s].update(prof[g])

    rng = random.Random(SEED)
    groups = [g for g in prof if g not in out]
    rng.shuffle(groups)
    rarity = {k: 1.0 / max(total[k], 1) for k in keys}
    groups.sort(key=lambda g: -max(prof[g][k] * rarity[k] for k in keys if k != "_images"))
    for g in groups:
        best, best_gain = None, None
        for s in RATIOS:
            gain = 0.0
            for k in keys:
                if prof[g][k] == 0 or target[s][k] == 0:
                    continue
                deficit = (target[s][k] - have[s][k]) / target[s][k]
                gain += deficit * prof[g][k] * rarity[k]
            if best_gain is None or gain > best_gain:
                best, best_gain = s, gain
        out[g] = best
        have[best].update(prof[g])
    return out


def to_yolo(boxes: list[dict], w: int, h: int) -> list[str]:
    lines = []
    for b in boxes:
        x1, y1, x2, y2 = b["xyxy"]
        x1, x2 = max(0, min(x1, w)), max(0, min(x2, w))
        y1, y2 = max(0, min(y1, h)), max(0, min(y2, h))
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        cid = CLASSES.index(b["cls"])
        lines.append(f"{cid} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                     f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    return lines


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "manifest.csv")
    ann = json.loads(LABELS.read_text())
    df["status"] = df["image_id"].map(lambda i: ann.get(i, {}).get("status", "missing"))
    excluded = df[df["status"] != "labeled"]
    df = df[df["status"] == "labeled"].reset_index(drop=True)

    cfg = yaml.safe_load((ROOT / "configs" / "split.yaml").read_text())
    forced = {g: "test" for g in cfg.get("force_test_groups", [])}
    forced.update({g: "val" for g in cfg.get("force_val_groups", [])})
    forced.update({g: "train" for g in cfg.get("force_train_groups", [])})
    prof = group_profiles(df, ann)
    g2s = assign(prof, forced)
    df["split"] = df["group"].map(g2s)

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)
    for s in RATIOS:
        part = df[df["split"] == s]
        (SPLIT_DIR / f"{s}.txt").write_text("\n".join(part["image_id"]) + "\n")
        (YOLO_DIR / s / "images").mkdir(parents=True)
        (YOLO_DIR / s / "labels").mkdir(parents=True)
        for row in part.itertuples():
            dst = YOLO_DIR / s / "images" / f"{row.image_id}.jpg"
            dst.symlink_to(RAW / row.file)
            lines = to_yolo(ann[row.image_id]["boxes"], row.width, row.height)
            (YOLO_DIR / s / "labels" / f"{row.image_id}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))

    (YOLO_DIR / "data.yaml").write_text(yaml.safe_dump({
        "path": str(YOLO_DIR), "train": "train/images", "val": "val/images", "test": "test/images",
        "names": {i: c for i, c in enumerate(CLASSES)}}, sort_keys=False))
    df[["image_id", "file", "group", "source", "split"]].to_csv(SPLIT_DIR / "assignment.csv", index=False)
    excluded[["image_id", "file", "status"]].assign(
        reason=excluded["image_id"].map(lambda i: ann.get(i, {}).get("reason", ""))
    ).to_csv(SPLIT_DIR / "excluded.csv", index=False)

    digest = hashlib.sha256()
    for s in RATIOS:
        digest.update((SPLIT_DIR / f"{s}.txt").read_bytes())
    (SPLIT_DIR / "SPLIT_SHA256").write_text(digest.hexdigest() + "\n")

    summary = []
    for s in RATIOS:
        part = df[df["split"] == s]
        c = Counter()
        n_boxes = Counter()
        for i in part["image_id"]:
            bx = ann[i]["boxes"]
            c.update({b["cls"] for b in bx})
            n_boxes.update(b["cls"] for b in bx)
            if not bx:
                c["clean"] += 1
        summary.append({"split": s, "images": len(part), "groups": part["group"].nunique(),
                        **{f"img_{k}": c[k] for k in list(CLASSES) + ["clean"]},
                        **{f"box_{k}": n_boxes[k] for k in CLASSES}})
    out = pd.DataFrame(summary)
    out.to_csv(SPLIT_DIR / "summary.csv", index=False)
    print(out.to_string(index=False))
    print("excluded:", len(excluded))


if __name__ == "__main__":
    main()
