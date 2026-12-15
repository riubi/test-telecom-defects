"""Сборка data/labels/annotations.json из файлов решений ручной проверки.

Запуск: python -m src.build_labels
Каждый кадр получает статус: labeled (рамки или проверенный чистый кадр), excluded (с причиной)
или missing (решения нет - в обучение не попадает).
"""
from __future__ import annotations

import json
import re
from collections import Counter

import pandas as pd

from src.common import ROOT

REVIEW = ROOT / "data" / "labels" / "review"
OUT = ROOT / "data" / "labels" / "annotations.json"
PROPOSALS = ROOT / "artifacts" / "proposals.json"
CLS = {"co": "corrosion", "cr": "crack", "fo": "foreign_object"}
SEV = {"L": "low", "M": "medium", "H": "high"}
TOKEN = re.compile(r"^(k(?P<k>\d+)(=(?P<kc>co|cr|fo))?|b=(?P<bc>co|cr|fo):(?P<box>[\d.,]+))(:(?P<s>[LMH]))?$")


def parse_line(line: str) -> tuple[str, list[str], str] | None:
    body, _, comment = line.partition("#")
    if ":" not in body:
        return None
    image_id, _, tokens = body.partition(":")
    return image_id.strip(), tokens.split(), comment.strip()


def resolve(image_id: str, tokens: list[str], comment: str, proposals: dict, size: tuple[int, int]) -> dict:
    if tokens == ["x"]:
        return {"status": "excluded", "reason": comment or "excluded", "boxes": []}
    if tokens == ["."]:
        return {"status": "labeled", "boxes": []}
    w, h = size
    boxes = []
    for t in tokens:
        m = TOKEN.match(t)
        if not m:
            raise ValueError(f"{image_id}: bad token {t!r}")
        if m["k"]:
            cand = proposals[image_id][int(m["k"]) - 1]
            cls = CLS[m["kc"]] if m["kc"] else cand["cls"]
            xyxy = cand["xyxy"]
            origin = "proposal"
        else:
            cls = CLS[m["bc"]]
            xyxy = [float(v) for v in m["box"].split(",")]
            if len(xyxy) != 4:
                raise ValueError(f"{image_id}: box needs 4 numbers: {t!r}")
            origin = "manual"
        x1, y1, x2, y2 = xyxy
        xyxy = [max(0.0, min(x1, w)), max(0.0, min(y1, h)), max(0.0, min(x2, w)), max(0.0, min(y2, h))]
        if xyxy[2] - xyxy[0] < 4 or xyxy[3] - xyxy[1] < 4:
            raise ValueError(f"{image_id}: degenerate box {t!r}")
        boxes.append({"cls": cls, "xyxy": [round(v, 1) for v in xyxy],
                      "severity": SEV.get(m["s"]), "origin": origin})
    return {"status": "labeled", "boxes": boxes, **({"note": comment} if comment else {})}


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "manifest.csv").set_index("image_id")
    proposals = json.loads(PROPOSALS.read_text())
    ann: dict[str, dict] = {}
    for path in sorted(REVIEW.glob("decisions_*.txt")):
        for line in path.read_text().splitlines():
            if line.startswith("#") or not line.strip():
                continue
            parsed = parse_line(line)
            if parsed is None:
                continue
            image_id, tokens, comment = parsed
            if image_id in ann:
                raise ValueError(f"duplicate decision for {image_id} in {path.name}")
            if image_id not in df.index:
                raise ValueError(f"unknown image {image_id} in {path.name}")
            row = df.loc[image_id]
            ann[image_id] = resolve(image_id, tokens, comment, proposals, (int(row.width), int(row.height)))
            ann[image_id]["file"] = row.file
    for image_id in df.index:
        ann.setdefault(image_id, {"status": "missing", "boxes": [], "file": df.loc[image_id, "file"]})
    OUT.write_text(json.dumps(dict(sorted(ann.items())), ensure_ascii=False, indent=1))

    status = Counter(a["status"] for a in ann.values())
    boxes = Counter(b["cls"] for a in ann.values() for b in a["boxes"])
    sev = Counter((b["cls"], b["severity"]) for a in ann.values() for b in a["boxes"])
    imgs = Counter(c for a in ann.values() for c in {b["cls"] for b in a["boxes"]})
    print("status:", dict(status))
    print("boxes:", dict(boxes))
    print("images with class:", dict(imgs))
    print("severity:", dict(sorted(sev.items(), key=str)))


if __name__ == "__main__":
    main()
