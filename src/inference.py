"""Общий инференс: проверка кадра -> YOLO -> пороги -> критичность -> JSON-ответ.

Используется демо, оценкой и CLI: python -m src.inference path/to/image.jpg
"""
from __future__ import annotations

import io
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError

from src.common import CLASS_RU, CLASSES, ROOT, SEVERITY_RU
from src.severity import (RuleParams, SeverityClassifier, crop_with_context, load_rule_params,
                          rule_severity)

WEIGHTS = ROOT / "artifacts" / "weights"
DEFAULT_DETECTOR = WEIGHTS / "detector_best.pt"
THRESHOLDS = ROOT / "configs" / "thresholds.json"
MAX_SIDE = 8000
MIN_SIDE = 64
BLUR_RETAKE, BLUR_WARN = 15.0, 40.0
EXPOSURE_RETAKE = 0.6
CONFLICT_IOU = 0.6
LEVEL_ORDER = {"low": 0, "medium": 1, "high": 2}
ACTIONS = {"high": "Срочный осмотр специалистом", "medium": "Плановый осмотр",
           "low": "Наблюдение при следующем обходе", None: "Нужен крупный план или ручная проверка"}


class InputError(ValueError):
    pass


def load_image(data: bytes) -> Image.Image:
    if not data:
        raise InputError("Пустой файл")
    try:
        img = Image.open(io.BytesIO(data))
        img.verify()
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise InputError(f"Файл не распознан как изображение: {exc}") from exc
    if min(img.size) < MIN_SIDE or max(img.size) > MAX_SIDE:
        raise InputError(f"Недопустимый размер {img.size[0]}x{img.size[1]}")
    return img


def quality_check(img: Image.Image) -> tuple[str, list[str]]:
    """'ok' | 'warn' | 'retake' и список причин."""
    gray = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2GRAY)
    if max(gray.shape) > 1280:
        k = 1280 / max(gray.shape)
        gray = cv2.resize(gray, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    lap = cv2.Laplacian(gray, cv2.CV_64F).var()
    dark, bright = (gray < 16).mean(), (gray > 239).mean()
    reasons, status = [], "ok"
    if lap < BLUR_RETAKE:
        status, reasons = "retake", reasons + [f"Сильный смаз (резкость {lap:.0f})"]
    elif lap < BLUR_WARN:
        status, reasons = "warn", reasons + [f"Пониженная резкость ({lap:.0f})"]
    if dark > EXPOSURE_RETAKE:
        status, reasons = "retake", reasons + [f"Недоэкспонирован ({dark:.0%} тёмных пикселей)"]
    if bright > EXPOSURE_RETAKE:
        status, reasons = "retake", reasons + [f"Пересвечен ({bright:.0%} светлых пикселей)"]
    return status, reasons


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


@dataclass
class Thresholds:
    high: dict = field(default_factory=lambda: {c: 0.35 for c in CLASSES})
    low: dict = field(default_factory=lambda: {c: 0.15 for c in CLASSES})

    @classmethod
    def load(cls, path: Path = THRESHOLDS) -> "Thresholds":
        if not path.exists():
            return cls()
        d = json.loads(path.read_text())
        return cls(high=d["high"], low=d["low"])

    def decide(self, cls_name: str, conf: float) -> str | None:
        """None - скрыть, 'review' - показать пунктиром, 'confirmed' - сплошной рамкой."""
        if conf >= self.high[cls_name]:
            return "confirmed"
        if conf >= self.low[cls_name]:
            return "review"
        return None


def postprocess(raw: list[dict], thr: Thresholds) -> list[dict]:
    """raw: [{'cls','conf','xyxy'}] после NMS внутри класса. Пороги + конфликты классов."""
    kept = []
    for r in sorted(raw, key=lambda r: -r["conf"]):
        state = thr.decide(r["cls"], r["conf"])
        if state:
            kept.append({**r, "state": state})
    for i, a in enumerate(kept):
        for b in kept[i + 1:]:
            if a["cls"] != b["cls"] and iou(a["xyxy"], b["xyxy"]) >= CONFLICT_IOU:
                b["state"] = "review"
                b["conflict_with"] = a["cls"]
    return kept


def aggregate(detections: list[dict], quality: str) -> dict:
    if quality == "retake":
        return {"status": "retake", "priority": None, "needs_review": True}
    if not detections:
        return {"status": "no_detections", "priority": None, "needs_review": quality == "warn"}
    known = [d["severity"] for d in detections if d["severity"] and d["state"] == "confirmed"]
    priority = max(known, key=LEVEL_ORDER.get) if known else None
    needs_review = (quality == "warn" or any(d["state"] == "review" for d in detections)
                    or any(d["severity"] is None for d in detections))
    return {"status": "detected", "priority": priority, "needs_review": needs_review}


class DefectAnalyzer:
    def __init__(self, detector: Path = DEFAULT_DETECTOR, severity_mode: str = "auto",
                 imgsz: int = 640, device: str | None = None):
        from ultralytics import YOLO
        import torch

        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = YOLO(str(detector))
        self.imgsz = imgsz
        self.thr = Thresholds.load()
        self.rules: RuleParams = load_rule_params(WEIGHTS / "severity_rules.json")
        clf_path = WEIGHTS / "severity_effnet_b0.pt"
        cfg = json.loads(THRESHOLDS.read_text()) if THRESHOLDS.exists() else {}
        use_clf = severity_mode == "classifier" or (severity_mode == "auto" and cfg.get("severity") == "classifier")
        self.clf = SeverityClassifier(clf_path, self.device) if use_clf and clf_path.exists() else None
        self.min_low = min(self.thr.low.values())

    def detect_raw(self, img: Image.Image) -> list[dict]:
        res = self.model.predict(img, imgsz=self.imgsz, conf=self.min_low, iou=0.5,
                                 device=self.device, verbose=False)[0]
        out = []
        for box, conf, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                                res.boxes.cls.cpu().numpy().astype(int)):
            out.append({"cls": self.model.names[c], "conf": float(conf),
                        "xyxy": [float(v) for v in box]})
        return out

    def severity(self, img: Image.Image, cls_name: str, xyxy) -> tuple[str | None, str, str]:
        crop = crop_with_context(img, xyxy)
        if self.clf is not None:
            level, p = self.clf.predict(cls_name, crop)
            if level is None:
                return None, "unknown", f"Классификатор не уверен ({p:.2f})"
            return level, "classifier", f"EfficientNet-B0, вероятность уровня {p:.2f}"
        level, reason = rule_severity(cls_name, crop, self.rules)
        source = "subtype_rule" if cls_name == "corrosion" else "class_default"
        return level, source, reason

    def analyze(self, img: Image.Image, image_id: str = "upload") -> dict:
        quality, q_reasons = quality_check(img)
        dets = [] if quality == "retake" else postprocess(self.detect_raw(img), self.thr)
        out = []
        for k, d in enumerate(dets, 1):
            level, source, reason = self.severity(img, d["cls"], d["xyxy"])
            if d["state"] == "review" and source != "unknown":
                reason += "; находка требует подтверждения"
            out.append({"id": k, "bbox_xyxy": [round(v) for v in d["xyxy"]], "class": d["cls"],
                        "class_ru": CLASS_RU[d["cls"]], "confidence": round(d["conf"], 3),
                        "state": d["state"], "severity": level, "severity_ru": SEVERITY_RU[level],
                        "severity_source": source, "reason": reason, "action": ACTIONS[level],
                        **({"conflict_with": d["conflict_with"]} if "conflict_with" in d else {})})
        summary = aggregate(out, quality)
        return {"image_id": image_id, "size_wh": list(img.size), **summary,
                "quality": {"status": quality, "reasons": q_reasons}, "detections": out}


SEV_COLOR = {"high": (230, 30, 30), "medium": (255, 170, 0), "low": (40, 170, 60), None: (150, 150, 150)}


def _font(size: int):
    for name in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        if Path(name).exists():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default()


def draw(img: Image.Image, result: dict) -> Image.Image:
    out = img.copy()
    d = ImageDraw.Draw(out)
    lw = max(2, round(max(img.size) / 320))
    f = _font(max(12, round(max(img.size) / 40)))
    for det in result["detections"]:
        x1, y1, x2, y2 = det["bbox_xyxy"]
        c = SEV_COLOR[det["severity"]]
        if det["state"] == "confirmed":
            d.rectangle([x1, y1, x2, y2], outline=c, width=lw)
        else:
            step = lw * 4
            for x in range(int(x1), int(x2), step * 2):
                d.line([(x, y1), (min(x + step, x2), y1)], fill=c, width=lw)
                d.line([(x, y2), (min(x + step, x2), y2)], fill=c, width=lw)
            for y in range(int(y1), int(y2), step * 2):
                d.line([(x1, y), (x1, min(y + step, y2))], fill=c, width=lw)
                d.line([(x2, y), (x2, min(y + step, y2))], fill=c, width=lw)
        tag = f"#{det['id']} {det['confidence']:.2f}" + ("" if det["state"] == "confirmed" else " ?")
        tb = d.textbbox((x1, y1), tag, font=f)
        ty = y1 - (tb[3] - tb[1]) - 4 if y1 > (tb[3] - tb[1]) + 4 else y1
        d.rectangle([x1, ty, x1 + tb[2] - tb[0] + 6, ty + tb[3] - tb[1] + 4], fill=c)
        d.text((x1 + 3, ty), tag, fill=(255, 255, 255), font=f)
    return out


def main() -> None:
    path = Path(sys.argv[1])
    analyzer = DefectAnalyzer()
    img = load_image(path.read_bytes())
    res = analyzer.analyze(img, path.stem)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    draw(img, res).save(ROOT / "artifacts" / f"{path.stem}_annotated.png")


if __name__ == "__main__":
    main()
