"""Классификатор критичности EfficientNet-B0 на вырезках эталонных рамок.

Запуск: python -m src.severity_model --epochs 25
Сохраняет artifacts/weights/severity_effnet_b0.pt и reports/severity_train.json
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from src.common import CLASSES, RAW, ROOT, SEVERITIES
from src.severity import calibrate_rules, crop_with_context, macro_f1, rule_severity

WEIGHTS = ROOT / "artifacts" / "weights"
IMNET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


class SeverityNet(nn.Module):
    def __init__(self, n_classes: int, n_levels: int = len(SEVERITIES)):
        super().__init__()
        backbone = models.efficientnet_b0(weights=None)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.cls_emb = nn.Embedding(n_classes, 16)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(1280 + 16, n_levels))

    def forward(self, x, cls_idx):
        f = self.pool(self.features(x)).flatten(1)
        return self.head(torch.cat([f, self.cls_emb(cls_idx)], dim=1))


def build_model(n_classes: int) -> SeverityNet:
    return SeverityNet(n_classes)


def eval_transform():
    return transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                               transforms.Normalize(*IMNET)])


def train_transform():
    return transforms.Compose([
        transforms.Resize((240, 240)), transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(), transforms.RandomRotation(10),
        transforms.ColorJitter(0.2, 0.2, 0.1, 0.0),
        transforms.ToTensor(), transforms.Normalize(*IMNET)])


def jitter(xyxy, rng: random.Random, frac: float = 0.10):
    x1, y1, x2, y2 = xyxy
    w, h = x2 - x1, y2 - y1
    return [x1 + rng.uniform(-frac, frac) * w, y1 + rng.uniform(-frac, frac) * h,
            x2 + rng.uniform(-frac, frac) * w, y2 + rng.uniform(-frac, frac) * h]


def load_items(split: str, ann: dict, files: dict) -> list[dict]:
    ids = (ROOT / "data" / "splits" / f"{split}.txt").read_text().split()
    items = []
    for i in ids:
        for b in ann[i]["boxes"]:
            if b.get("severity") in SEVERITIES:
                items.append({"image_id": i, "file": files[i], "cls": b["cls"],
                              "xyxy": b["xyxy"], "severity": b["severity"]})
    return items


class CropDataset(torch.utils.data.Dataset):
    def __init__(self, items, train: bool, seed: int = 42):
        self.items, self.train = items, train
        self.tf = train_transform() if train else eval_transform()
        self.rng = random.Random(seed)
        self.cache: dict[str, Image.Image] = {}

    def __len__(self):
        return len(self.items)

    def image(self, file):
        if file not in self.cache:
            self.cache[file] = Image.open(RAW / file).convert("RGB")
        return self.cache[file]

    def __getitem__(self, k):
        it = self.items[k]
        box = jitter(it["xyxy"], self.rng) if self.train else it["xyxy"]
        crop = crop_with_context(self.image(it["file"]), box)
        return (self.tf(crop), CLASSES.index(it["cls"]), SEVERITIES.index(it["severity"]))


def evaluate(model, loader, device):
    model.eval()
    ys, ps, confs = [], [], []
    with torch.no_grad():
        for x, c, y in loader:
            prob = torch.softmax(model(x.to(device), c.to(device)), 1).cpu()
            ys += y.tolist()
            ps += prob.argmax(1).tolist()
            confs += prob.max(1).values.tolist()
    return ys, ps, confs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-conf", type=float, default=0.5,
                    help="ниже этой вероятности уровень не выдаётся (undefined)")
    args = ap.parse_args()
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    import pandas as pd
    ann = json.loads((ROOT / "data" / "labels" / "annotations.json").read_text())
    files = dict(pd.read_csv(ROOT / "data" / "manifest.csv")[["image_id", "file"]].values)
    tr, va = load_items("train", ann, files), load_items("val", ann, files)

    # Калибровка правил на train - базовая линия для сравнения с классификатором.
    tr_samples = [(it["cls"], crop_with_context(Image.open(RAW / it["file"]).convert("RGB"), it["xyxy"]),
                   it["severity"]) for it in tr]
    params = calibrate_rules(tr_samples)
    (WEIGHTS / "severity_rules.json").write_text(json.dumps(params.to_json(), indent=2))
    va_rule = [rule_severity(it["cls"], crop_with_context(Image.open(RAW / it["file"]).convert("RGB"),
                                                          it["xyxy"]), params)[0] for it in va]
    rule_f1 = macro_f1([it["severity"] for it in va], va_rule, SEVERITIES)

    model = build_model(len(CLASSES))
    sd = torch.load(WEIGHTS / "efficientnet_b0_rwightman-7f5810bc.pth", map_location="cpu")
    model.features.load_state_dict({k[len("features."):]: v for k, v in sd.items() if k.startswith("features.")})
    model.to(device)

    counts = np.bincount([SEVERITIES.index(it["severity"]) for it in tr], minlength=len(SEVERITIES))
    weights = torch.tensor(counts.sum() / np.maximum(counts, 1) / len(SEVERITIES), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=weights.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    tl = torch.utils.data.DataLoader(CropDataset(tr, True), batch_size=32, shuffle=True)
    vl = torch.utils.data.DataLoader(CropDataset(va, False), batch_size=64)

    best_f1, history, t0 = -1.0, [], time.time()
    for ep in range(args.epochs):
        model.train()
        loss_sum = 0.0
        for x, c, y in tl:
            opt.zero_grad()
            loss = crit(model(x.to(device), c.to(device)), y.to(device))
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
        sched.step()
        ys, ps, _ = evaluate(model, vl, device)
        f1 = macro_f1(ys, ps, range(len(SEVERITIES)))
        history.append({"epoch": ep + 1, "loss": loss_sum / len(tr), "val_macro_f1": f1})
        print(f"ep {ep + 1}: loss {loss_sum / len(tr):.3f} val macro-F1 {f1:.3f}", flush=True)
        if f1 > best_f1:
            best_f1 = f1
            torch.save({"state_dict": model.state_dict(), "classes": list(CLASSES),
                        "levels": list(SEVERITIES), "min_conf": args.min_conf}, WEIGHTS / "severity_effnet_b0.pt")

    report = {"train_crops": len(tr), "val_crops": len(va), "train_level_counts": counts.tolist(),
              "rule_params": params.to_json(), "val_macro_f1_rules": rule_f1,
              "val_macro_f1_classifier_best": best_f1, "epochs": args.epochs,
              "minutes": (time.time() - t0) / 60, "device": device, "history": history}
    (ROOT / "reports" / "severity_train.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"rules val macro-F1 {rule_f1:.3f} | classifier best {best_f1:.3f}")


if __name__ == "__main__":
    main()
