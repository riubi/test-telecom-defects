"""Предразметка open-vocabulary детектором Grounding DINO (только кандидаты для ручной проверки).

Запуск: python -m src.propose
Результат: artifacts/proposals.json - {image_id: [{"cls", "xyxy", "score", "phrase"}]}
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torchvision.ops import nms
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "CV_Dataset"
MODEL_DIR = ROOT / "artifacts" / "models" / "grounding-dino-tiny"
OUT = ROOT / "artifacts" / "proposals.json"

PROMPTS = {
    "corrosion": "rust. rusty corroded metal.",
    "crack": "crack. scratch on surface.",
    "foreign_object": "plastic bag. bird nest. cloth. debris.",
}
KEYWORDS = {
    "corrosion": ("rust", "corrod"),
    "crack": ("crack", "scratch"),
    "foreign_object": ("bag", "nest", "cloth", "debris"),
}
BOX_THR, TEXT_THR = 0.25, 0.2
MAX_AREA_FRAC = 0.9


def main() -> None:
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(MODEL_DIR)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL_DIR).to(device).eval()
    df = pd.read_csv(ROOT / "data" / "manifest.csv")
    result: dict[str, list] = {}
    for k, row in enumerate(df.itertuples()):
        image = Image.open(RAW / row.file).convert("RGB")
        dets = []
        for cls, prompt in PROMPTS.items():
            inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**inputs)
            res = processor.post_process_grounded_object_detection(
                out, inputs.input_ids, threshold=BOX_THR, text_threshold=TEXT_THR,
                target_sizes=[image.size[::-1]])[0]
            phrases = res["text_labels"]
            ok = [i for i, ph in enumerate(phrases) if any(k in ph for k in KEYWORDS[cls])]
            if not ok:
                continue
            boxes, scores = res["boxes"].cpu()[ok], res["scores"].cpu()[ok]
            phrases = [phrases[i] for i in ok]
            keep = nms(boxes, scores, 0.5)
            for i in keep.tolist():
                x1, y1, x2, y2 = boxes[i].tolist()
                if (x2 - x1) * (y2 - y1) > MAX_AREA_FRAC * image.width * image.height:
                    continue
                dets.append({"cls": cls, "xyxy": [round(v, 1) for v in (x1, y1, x2, y2)],
                             "score": round(float(scores[i]), 3), "phrase": phrases[i]})
        result[row.image_id] = dets
        if k % 50 == 0:
            print(f"{k}/{len(df)}", flush=True)
            OUT.write_text(json.dumps(result))
    OUT.write_text(json.dumps(result))
    print("done", sum(len(v) for v in result.values()), "proposals")


if __name__ == "__main__":
    main()
