"""Контактные листы для визуального аудита. Запуск: python -m src.contact_sheets"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "CV_Dataset"
OUT = ROOT / "artifacts" / "contact_sheets"
COLS, ROWS, THUMB = 6, 5, 213


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "manifest.csv").sort_values(["source", "file"])
    per = COLS * ROWS
    for s in range(0, len(df), per):
        chunk = df.iloc[s:s + per]
        sheet = Image.new("RGB", (COLS * THUMB, ROWS * THUMB), "white")
        draw = ImageDraw.Draw(sheet)
        for k, row in enumerate(chunk.itertuples()):
            im = Image.open(RAW / row.file).convert("RGB").resize((THUMB - 4, THUMB - 4))
            x, y = (k % COLS) * THUMB, (k // COLS) * THUMB
            sheet.paste(im, (x + 2, y + 2))
            draw.rectangle([x + 2, y + 2, x + 70, y + 16], fill="black")
            draw.text((x + 4, y + 3), row.image_id, fill="yellow")
        sheet.save(OUT / f"sheet_{s // per:02d}.jpg", quality=88)
    print(f"{(len(df) + per - 1) // per} sheets -> {OUT}")


if __name__ == "__main__":
    main()
