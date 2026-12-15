"""Оценка критичности находки: калиброванные правила и классификатор EfficientNet-B0.

Критичность - приоритет осмотра, а не confidence детектора. Площадь рамки не используется:
приближение камеры меняет её без изменения состояния объекта.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.common import SEVERITIES

CLASS_DEFAULT = {"corrosion": "medium", "crack": "medium", "foreign_object": "medium"}
CONTEXT_PAD = 0.15


def crop_with_context(image: Image.Image, xyxy, pad: float = CONTEXT_PAD) -> Image.Image:
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    box = (max(0, int(x1 - pad * w)), max(0, int(y1 - pad * h)),
           min(image.width, int(x2 + pad * w)), min(image.height, int(y2 + pad * h)))
    return image.crop(box)


def color_features(crop: Image.Image) -> dict:
    hsv = cv2.cvtColor(np.asarray(crop.convert("RGB")), cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    rust = (h >= 3) & (h <= 25) & (s >= 70) & (v >= 35) & (v <= 235)
    dark = v < 45
    return {"rust_frac": float(rust.mean()), "dark_frac": float(dark.mean()),
            "sat_mean": float(s.mean()) / 255.0}


@dataclass
class RuleParams:
    rust_medium: float = 0.30
    dark_high: float = 0.10
    rust_for_high: float = 0.15

    def to_json(self) -> dict:
        return self.__dict__.copy()


def rule_severity(cls: str, crop: Image.Image, p: RuleParams) -> tuple[str, str]:
    """Возвращает (уровень, обоснование)."""
    if cls != "corrosion":
        return CLASS_DEFAULT[cls], "Уровень класса по умолчанию"
    f = color_features(crop)
    if f["dark_frac"] >= p.dark_high and f["rust_frac"] >= p.rust_for_high:
        return "high", f"Тёмная полость в зоне ржавчины ({f['dark_frac']:.0%}): возможна сквозная коррозия"
    if f["rust_frac"] >= p.rust_medium:
        return "medium", f"Ржавчина занимает {f['rust_frac']:.0%} области"
    return "low", f"Поверхностные следы ржавчины ({f['rust_frac']:.0%} области)"


def calibrate_rules(samples: list[tuple[str, Image.Image, str]]) -> RuleParams:
    """Подбор порогов правил по macro-F1 на train-вырезках коррозии."""
    feats = [(color_features(c), y) for cls, c, y in samples if cls == "corrosion"]
    best, best_f1 = RuleParams(), -1.0
    for rm in np.arange(0.10, 0.65, 0.05):
        for dh in np.arange(0.04, 0.30, 0.02):
            for rh in (0.05, 0.10, 0.15, 0.20):
                p = RuleParams(float(rm), float(dh), float(rh))
                pred = []
                for f, _ in feats:
                    if f["dark_frac"] >= p.dark_high and f["rust_frac"] >= p.rust_for_high:
                        pred.append("high")
                    elif f["rust_frac"] >= p.rust_medium:
                        pred.append("medium")
                    else:
                        pred.append("low")
                f1 = macro_f1([y for _, y in feats], pred, SEVERITIES)
                if f1 > best_f1:
                    best, best_f1 = p, f1
    return best


def macro_f1(y_true, y_pred, labels) -> float:
    f1s = []
    for c in labels:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        if tp + fp + fn == 0:
            continue
        f1s.append(2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else 0.0


class SeverityClassifier:
    """EfficientNet-B0 по вырезке с контекстом; на вход также подаётся класс дефекта."""

    def __init__(self, weights: Path, device: str = "cpu"):
        import torch
        from src.severity_model import build_model, eval_transform

        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        self.model = build_model(len(ckpt["classes"]))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval().to(device)
        self.levels = ckpt["levels"]
        self.classes = ckpt["classes"]
        self.tf = eval_transform()
        self.device = device
        self.min_conf = ckpt.get("min_conf", 0.0)

    def predict(self, cls: str, crop: Image.Image) -> tuple[str | None, float]:
        import torch

        x = self.tf(crop.convert("RGB")).unsqueeze(0).to(self.device)
        c = torch.tensor([self.classes.index(cls)], device=self.device)
        with torch.no_grad():
            prob = torch.softmax(self.model(x, c), dim=1)[0].cpu().numpy()
        k = int(prob.argmax())
        if prob[k] < self.min_conf:
            return None, float(prob[k])
        return self.levels[k], float(prob[k])


def load_rule_params(path: Path) -> RuleParams:
    if path.exists():
        return RuleParams(**json.loads(path.read_text()))
    return RuleParams()
