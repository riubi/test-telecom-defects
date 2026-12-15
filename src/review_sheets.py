"""Листы ручной проверки: кандидаты с номерами поверх изображения и сетка 80 px.

Запуск: python -m src.review_sheets [--source proposals|labels] [--ids img0001,img0002]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "CV_Dataset"
COLORS = {"corrosion": (255, 140, 0), "crack": (0, 200, 255), "foreign_object": (255, 0, 200)}
SEV_COLORS = {"low": (60, 200, 60), "medium": (255, 200, 0), "high": (255, 40, 40)}
CELL, COLS, ROWS = 420, 3, 3
TAG_SIZE = 22


def font(size: int):
    for name in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/Library/Fonts/Arial.ttf"):
        if Path(name).exists():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default()


def render(image_id: str, file: str, boxes: list[dict], cell: int = CELL) -> Image.Image:
    im = Image.open(RAW / file).convert("RGB")
    s = cell / im.width
    im = im.resize((cell, int(im.height * s)))
    d = ImageDraw.Draw(im, "RGBA")
    for g in range(80, 640, 80):
        d.line([(g * s, 0), (g * s, im.height)], fill=(255, 255, 255, 70))
        d.line([(0, g * s), (im.width, g * s)], fill=(255, 255, 255, 70))
    f, fs = font(15), font(TAG_SIZE)
    for k, b in enumerate(boxes, 1):
        x1, y1, x2, y2 = [v * s for v in b["xyxy"]]
        c = COLORS.get(b["cls"], (255, 255, 255))
        d.rectangle([x1, y1, x2, y2], outline=c, width=3)
        tag = f"{k}{b['cls'][:2]}"
        if "score" in b:
            tag += f" {b['score']:.2f}"
        if b.get("severity"):
            tag += f" {b['severity'][0].upper()}"
        d.rectangle([x1, y1, x1 + TAG_SIZE * 0.62 * len(tag) + 4, y1 + TAG_SIZE + 4], fill=(0, 0, 0, 180))
        d.text((x1 + 2, y1), tag, fill=c, font=fs)
    d.rectangle([0, 0, 80, 20], fill=(0, 0, 0, 200))
    d.text((3, 2), image_id, fill=(255, 255, 0), font=f)
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="proposals", choices=["proposals", "labels"])
    ap.add_argument("--ids", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--min-score", type=float, default=0.0)
    ap.add_argument("--grid", type=int, default=COLS, help="кадров в строке и столбце листа")
    args = ap.parse_args()
    cols = rows_n = args.grid

    df = pd.read_csv(ROOT / "data" / "manifest.csv").sort_values(["source", "file"])
    if args.source == "proposals":
        data = json.loads((ROOT / "artifacts" / "proposals.json").read_text())
    else:
        data = {k: v["boxes"] for k, v in
                json.loads((ROOT / "data" / "labels" / "annotations.json").read_text()).items()}
    if args.ids:
        wanted = args.ids.split(",")
        df = df.set_index("image_id").loc[wanted].reset_index()
    out = Path(args.out) if args.out else ROOT / "artifacts" / f"review_{args.source}"
    out.mkdir(parents=True, exist_ok=True)
    per = cols * rows_n
    rows = list(df.itertuples())
    for s in range(0, len(rows), per):
        sheet = Image.new("RGB", (cols * CELL, rows_n * CELL), "black")
        for k, row in enumerate(rows[s:s + per]):
            boxes = [b for b in data.get(row.image_id, []) if b.get("score", 1) >= args.min_score]
            sheet.paste(render(row.image_id, row.file, boxes), ((k % cols) * CELL, (k // cols) * CELL))
        sheet.save(out / f"r_{s // per:03d}.jpg", quality=90)
    print(f"{(len(rows) + per - 1) // per} sheets -> {out}")


if __name__ == "__main__":
    main()
