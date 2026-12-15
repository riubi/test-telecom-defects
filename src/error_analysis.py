"""Отбор реальных ошибок модели при рабочих порогах и панели эталон / прогноз.

Запуск (после evaluate tune/test): python -m src.error_analysis --split val --split test
Результат: reports/errors/<split>_<image_id>_<type>.jpg и reports/errors/cases.json
"""
from __future__ import annotations

import argparse
import json

import pandas as pd
from PIL import Image, ImageDraw

from src.common import CLASS_RU, RAW, ROOT
from src.inference import _font, iou
from src.metrics import match_image
from src.severity import SeverityClassifier, crop_with_context, load_rule_params, rule_severity

OUT = ROOT / "reports" / "errors"
WEIGHTS = ROOT / "artifacts" / "weights"
CLS_COLOR = {"corrosion": (255, 140, 0), "crack": (0, 190, 255), "foreign_object": (230, 0, 200)}
SHORT = {"corrosion": "co", "crack": "cr", "foreign_object": "fo"}
PANEL = 512


def find_cases(preds: dict, gts: dict, thr: dict) -> list[dict]:
    cases = []
    for i, g in gts.items():
        ps = [p for p in preds.get(i, []) if p["conf"] >= thr[p["cls"]]]
        pairs, fps, fns = match_image(ps, g)
        agn_pairs, _, _ = match_image(ps, g, class_aware=False)
        for pi, gi, _ in agn_pairs:
            if ps[pi]["cls"] != g[gi]["cls"]:
                cases.append({"image_id": i, "type": "class_confusion", "gt": g[gi], "pred": ps[pi],
                              "detail": f"{g[gi]['cls']} -> {ps[pi]['cls']}"})
        for gi in fns:
            best = max((iou(p["xyxy"], g[gi]["xyxy"]) for p in ps if p["cls"] == g[gi]["cls"]), default=0.0)
            if 0.1 <= best < 0.5:
                cases.append({"image_id": i, "type": "localization", "gt": g[gi],
                              "detail": f"лучший IoU {best:.2f} < 0.5"})
            elif not any(c["image_id"] == i and c["type"] == "class_confusion" and c["gt"] is g[gi] for c in cases):
                cases.append({"image_id": i, "type": "missed", "gt": g[gi], "detail": f"пропущен {g[gi]['cls']}"})
        for pi in fps:
            kind = "fp_clean_image" if not g else "false_positive"
            cases.append({"image_id": i, "type": kind, "pred": ps[pi],
                          "detail": f"{ps[pi]['cls']} conf {ps[pi]['conf']:.2f}"})
        for pi, gi, v in pairs:
            cases.append({"image_id": i, "type": "_tp", "gt": g[gi], "pred": ps[pi], "iou": v})
    return cases


def severity_cases(cases: list[dict], man, mode: str) -> list[dict]:
    rules = load_rule_params(WEIGHTS / "severity_rules.json")
    clf_path = WEIGHTS / "severity_effnet_b0.pt"
    clf = SeverityClassifier(clf_path) if mode == "classifier" and clf_path.exists() else None
    out = []
    for c in cases:
        if c["type"] != "_tp" or not c["gt"].get("severity"):
            continue
        img = Image.open(RAW / man.loc[c["image_id"], "file"]).convert("RGB")
        crop = crop_with_context(img, c["pred"]["xyxy"])
        lvl = clf.predict(c["pred"]["cls"], crop)[0] if clf else rule_severity(c["pred"]["cls"], crop, rules)[0]
        if lvl != c["gt"]["severity"]:
            out.append({**c, "type": "severity", "pred_severity": lvl,
                        "detail": f"критичность {c['gt']['severity']} -> {lvl}"})
    return out


def render(image_id: str, file: str, gts: list[dict], preds: list[dict], title: str) -> Image.Image:
    img = Image.open(RAW / file).convert("RGB")
    s = PANEL / max(img.size)
    img = img.resize((round(img.width * s), round(img.height * s)))
    f_tag, f_title = _font(14), _font(15)
    panels = []
    for name, boxes in (("Эталон", gts), ("Прогноз", preds)):
        im = img.copy()
        d = ImageDraw.Draw(im)
        for b in boxes:
            x1, y1, x2, y2 = [v * s for v in b["xyxy"]]
            col = CLS_COLOR[b["cls"]]
            d.rectangle([x1, y1, x2, y2], outline=col, width=3)
            tag = SHORT[b["cls"]] + (f" {b['conf']:.2f}" if "conf" in b else "")
            tag += f" {b['severity'][0].upper()}" if b.get("severity") else ""
            tb = d.textbbox((x1 + 3, y1), tag, font=f_tag)
            d.rectangle([x1, y1, tb[2] + 3, tb[3] + 2], fill=(0, 0, 0))
            d.text((x1 + 3, y1), tag, fill=col, font=f_tag)
        tb = d.textbbox((4, 2), name, font=f_tag)
        d.rectangle([0, 0, tb[2] + 4, tb[3] + 3], fill=(0, 0, 0))
        d.text((4, 2), name, fill=(255, 255, 0), font=f_tag)
        panels.append(im)
    out = Image.new("RGB", (img.width * 2 + 8, img.height + 26), "white")
    out.paste(panels[0], (0, 26))
    out.paste(panels[1], (img.width + 8, 26))
    ImageDraw.Draw(out).text((4, 4), title, fill=(0, 0, 0), font=f_title)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", action="append", default=[])
    ap.add_argument("--per-type", type=int, default=3)
    args = ap.parse_args()
    splits = args.split or ["val", "test"]
    cfg = json.loads((ROOT / "configs" / "thresholds.json").read_text())
    ann = json.loads((ROOT / "data" / "labels" / "annotations.json").read_text())
    man = pd.read_csv(ROOT / "data" / "manifest.csv").set_index("image_id")
    OUT.mkdir(parents=True, exist_ok=True)
    for f in OUT.glob("*.jpg"):
        f.unlink()
    selected, counts = [], {}
    for split in splits:
        preds = json.loads((ROOT / "reports" / f"preds_{split}.json").read_text())
        ids = (ROOT / "data" / "splits" / f"{split}.txt").read_text().split()
        gts = {i: ann[i]["boxes"] for i in ids}
        cases = find_cases(preds, gts, cfg["high"])
        cases += severity_cases(cases, man, cfg["severity"])
        cases = [c for c in cases if c["type"] != "_tp"]
        counts[split] = pd.Series([c["type"] for c in cases]).value_counts().to_dict()
        for kind in ("missed", "fp_clean_image", "false_positive", "class_confusion", "localization", "severity"):
            pool = [c for c in cases if c["type"] == kind]
            pool.sort(key=lambda c: -(c.get("pred", {}).get("conf", 0)) if kind.startswith(("fp", "false"))
                      else c["image_id"])
            seen = set()
            for c in pool:
                if c["image_id"] in seen or len(seen) >= args.per_type:
                    continue
                seen.add(c["image_id"])
                i = c["image_id"]
                shown = [p for p in preds.get(i, []) if p["conf"] >= cfg["high"][p["cls"]]]
                title = f"{split} {i} [{man.loc[i, 'source']}] {kind}: {c['detail']}"
                name = f"{split}_{i}_{kind}.jpg"
                render(i, man.loc[i, "file"], gts[i], shown, title).save(OUT / name, quality=90)
                selected.append({"split": split, "image_id": i, "source": man.loc[i, "source"],
                                 "type": kind, "detail": c["detail"], "file": name,
                                 "gt_classes": [CLASS_RU[b["cls"]] for b in gts[i]]})
    (OUT / "cases.json").write_text(json.dumps({"counts": counts, "cases": selected},
                                               ensure_ascii=False, indent=1))
    print(json.dumps(counts, ensure_ascii=False, indent=1))
    print(f"{len(selected)} panels -> {OUT}")


if __name__ == "__main__":
    main()
