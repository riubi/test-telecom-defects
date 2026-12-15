"""Аудит сырых данных: манифест, качество, дубли, группы для разбиения.

Запуск: python -m src.audit
"""
from __future__ import annotations

import hashlib
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "CV_Dataset"
OUT = ROOT / "data" / "manifest.csv"

RF_SUFFIX = re.compile(r"_(jpe?g|png)(_jpe?g|_jpg)?\.rf\.[0-9a-f]{32}\.jpg$", re.I)
DJI_TS = re.compile(r"^DJI_(\d{14})_(\d{4})")
PHASH_DUP_BITS = 6
DJI_SESSION_GAP_S = 15 * 60


def stem_of(name: str) -> str:
    return RF_SUFFIX.sub("", name)


def source_of(name: str) -> str:
    if name.startswith("DJI_"):
        return "drone_dji"
    if name.startswith("IMG_"):
        return "phone_img"
    if name.startswith("SurfaceCrack"):
        return "surface_crack"
    return "web_misc"


def phash(gray: np.ndarray) -> int:
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)[:8, :8]
    bits = (dct > np.median(dct[1:].ravel())).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class DSU:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)


def quality(path: Path) -> dict:
    data = path.read_bytes()
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    rgb = np.asarray(img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return {
        "sha256": hashlib.sha256(data).hexdigest(),
        "width": img.width,
        "height": img.height,
        "bytes": len(data),
        "lap_var": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "brightness": float(gray.mean()),
        "dark_frac": float((gray < 16).mean()),
        "bright_frac": float((gray > 239).mean()),
        "phash": phash(gray),
    }


def build_groups(df: pd.DataFrame) -> list[str]:
    n = len(df)
    dsu = DSU(n)
    by_stem: dict[str, int] = {}
    for i, s in enumerate(df["stem"]):
        key = s.lower()
        if key in by_stem:
            dsu.union(i, by_stem[key])
        else:
            by_stem[key] = i

    hashes = df["phash"].tolist()
    for i in range(n):
        for j in range(i + 1, n):
            if hamming(hashes[i], hashes[j]) <= PHASH_DUP_BITS:
                dsu.union(i, j)

    dji = []
    for i, name in enumerate(df["file"]):
        m = DJI_TS.match(name)
        if m:
            dji.append((datetime.strptime(m.group(1), "%Y%m%d%H%M%S"), i))
    dji.sort()
    for (t0, i0), (t1, i1) in zip(dji, dji[1:]):
        if (t1 - t0).total_seconds() <= DJI_SESSION_GAP_S:
            dsu.union(i0, i1)

    roots = [dsu.find(i) for i in range(n)]
    names = {}
    for i, r in enumerate(roots):
        names.setdefault(r, f"g{len(names):04d}")
    return [names[r] for r in roots]


def main() -> None:
    files = sorted(p for p in RAW.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    rows = []
    for p in files:
        row = {"file": p.name, "stem": stem_of(p.name), "source": source_of(p.name)}
        try:
            row.update(quality(p))
            row["decode_ok"] = True
        except Exception as exc:
            row.update(decode_ok=False, error=str(exc))
        rows.append(row)
    df = pd.DataFrame(rows)
    df = df[df["decode_ok"]].reset_index(drop=True)

    df["exact_dup_of"] = ""
    first = {}
    for i, h in enumerate(df["sha256"]):
        if h in first:
            df.loc[i, "exact_dup_of"] = df.loc[first[h], "file"]
        else:
            first[h] = i

    df["group"] = build_groups(df)
    df["flag_blur"] = df["lap_var"] < 40
    df["flag_dark"] = df["dark_frac"] > 0.35
    df["flag_overexposed"] = df["bright_frac"] > 0.35
    df["image_id"] = [f"img{i:04d}" for i in range(len(df))]
    df["phash"] = df["phash"].map(lambda x: f"{x:016x}")
    cols = ["image_id", "file", "stem", "source", "group", "sha256", "exact_dup_of", "phash",
            "width", "height", "bytes", "lap_var", "brightness", "dark_frac", "bright_frac",
            "flag_blur", "flag_dark", "flag_overexposed"]
    df[cols].to_csv(OUT, index=False)

    print(f"images: {len(files)}, decoded: {len(df)}, exact dups: {(df.exact_dup_of != '').sum()}")
    print("sources:", df["source"].value_counts().to_dict())
    print("groups:", df["group"].nunique(), "largest:", df["group"].value_counts().head(8).to_dict())
    print("flags: blur", int(df.flag_blur.sum()), "dark", int(df.flag_dark.sum()),
          "overexposed", int(df.flag_overexposed.sum()))
    print("sizes:", df.groupby(["width", "height"]).size().to_dict())


if __name__ == "__main__":
    main()
