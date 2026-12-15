from __future__ import annotations

import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src.common import CLASSES, ROOT
from src.inference import (InputError, Thresholds, aggregate, iou, load_image, postprocess,
                           quality_check)
from src.metrics import detection_report, match_image, select_thresholds
from src.split import to_yolo

SPLITS = ROOT / "data" / "splits"


def _jpeg(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    return buf.getvalue()


@pytest.mark.skipif(not (SPLITS / "assignment.csv").exists(), reason="split not built")
def test_split_has_no_group_or_hash_leakage():
    a = pd.read_csv(SPLITS / "assignment.csv")
    man = pd.read_csv(ROOT / "data" / "manifest.csv").set_index("image_id")
    assert a.groupby("group")["split"].nunique().max() == 1
    a["sha"] = a["image_id"].map(man["sha256"])
    assert a.groupby("sha")["split"].nunique().max() == 1
    sets = {s: set((SPLITS / f"{s}.txt").read_text().split()) for s in ("train", "val", "test")}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) and not (sets["val"] & sets["test"])


@pytest.mark.skipif(not (ROOT / "data" / "yolo" / "train" / "labels").exists(), reason="yolo export missing")
def test_yolo_labels_are_valid():
    for f in (ROOT / "data" / "yolo").glob("*/labels/*.txt"):
        for line in f.read_text().splitlines():
            c, *xywh = line.split()
            assert 0 <= int(c) < len(CLASSES)
            vals = list(map(float, xywh))
            assert all(0 <= v <= 1 for v in vals) and vals[2] > 0 and vals[3] > 0
        assert (f.parent.parent / "images" / f"{f.stem}.jpg").exists()


def test_yolo_conversion_roundtrip_and_clipping():
    lines = to_yolo([{"cls": "crack", "xyxy": [-10, 20, 330, 220]}], 640, 480)
    c, cx, cy, w, h = lines[0].split()
    assert int(c) == CLASSES.index("crack")
    x1 = (float(cx) - float(w) / 2) * 640
    x2 = (float(cx) + float(w) / 2) * 640
    assert x1 == pytest.approx(0, abs=0.01) and x2 == pytest.approx(330, abs=0.01)
    assert to_yolo([{"cls": "crack", "xyxy": [5, 5, 6, 6]}], 640, 480) == []


def test_iou_basic():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == pytest.approx(1)
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)
    assert iou([0, 0, 1, 1], [2, 2, 3, 3]) == 0


def test_two_thresholds_and_conflicts():
    thr = Thresholds(high={c: 0.5 for c in CLASSES}, low={c: 0.2 for c in CLASSES})
    raw = [{"cls": "corrosion", "conf": 0.9, "xyxy": [0, 0, 100, 100]},
           {"cls": "crack", "conf": 0.6, "xyxy": [2, 2, 100, 100]},
           {"cls": "foreign_object", "conf": 0.3, "xyxy": [300, 300, 350, 350]},
           {"cls": "crack", "conf": 0.1, "xyxy": [400, 400, 450, 450]}]
    out = postprocess(raw, thr)
    assert [d["state"] for d in out] == ["confirmed", "review", "review"]
    assert out[1]["conflict_with"] == "corrosion"


def test_aggregate_states():
    assert aggregate([], "ok") == {"status": "no_detections", "priority": None, "needs_review": False}
    assert aggregate([], "retake")["status"] == "retake"
    dets = [{"severity": "low", "state": "confirmed"}, {"severity": "high", "state": "confirmed"},
            {"severity": None, "state": "review"}]
    agg = aggregate(dets, "ok")
    assert agg["priority"] == "high" and agg["needs_review"]


def test_input_errors():
    with pytest.raises(InputError):
        load_image(b"")
    with pytest.raises(InputError):
        load_image(b"not an image at all")
    with pytest.raises(InputError):
        load_image(_jpeg(np.zeros((20, 20, 3), dtype=np.uint8)))
    img = load_image(_jpeg(np.full((200, 300, 3), 128, dtype=np.uint8)))
    assert img.size == (300, 200)


def test_quality_retake_on_flat_image():
    flat = Image.fromarray(np.full((256, 256, 3), 128, dtype=np.uint8))
    assert quality_check(flat)[0] == "retake"
    rng = np.random.default_rng(0)
    textured = Image.fromarray(rng.integers(0, 255, (256, 256, 3), dtype=np.uint8))
    assert quality_check(textured)[0] == "ok"


def test_matching_counts_fp_fn():
    gts = [{"cls": "corrosion", "xyxy": [0, 0, 10, 10]}, {"cls": "crack", "xyxy": [20, 20, 30, 30]}]
    preds = [{"cls": "corrosion", "conf": 0.9, "xyxy": [0, 0, 10, 11]},
             {"cls": "corrosion", "conf": 0.8, "xyxy": [0, 0, 10, 10]},
             {"cls": "crack", "conf": 0.7, "xyxy": [50, 50, 60, 60]}]
    pairs, fp, fn = match_image(preds, gts)
    assert len(pairs) == 1 and sorted(fp) == [1, 2] and fn == [1]
    rep = detection_report({"a": preds}, {"a": gts}, {c: 0.0 for c in CLASSES})
    assert rep["n_tp"] == 1 and rep["n_fp"] == 2 and rep["n_fn"] == 1


def test_threshold_selection_respects_order():
    gts = {"a": [{"cls": c, "xyxy": [0, 0, 10, 10]} for c in CLASSES]}
    preds = {"a": [{"cls": c, "conf": 0.7, "xyxy": [0, 0, 10, 10]} for c in CLASSES] +
             [{"cls": "corrosion", "conf": 0.3, "xyxy": [50, 50, 60, 60]}]}
    sel = select_thresholds(preds, gts)
    for c in CLASSES:
        assert sel["low"][c] <= sel["high"][c]
    assert sel["high"]["corrosion"] > 0.3


def test_coco_ap_perfect_and_half():
    from src.model_select import map5095, per_image_records
    g = [{"cls": "corrosion", "xyxy": [0, 0, 100, 100]}, {"cls": "corrosion", "xyxy": [200, 200, 300, 300]}]
    perfect = [{**b, "conf": 0.9} for b in g]
    assert map5095([per_image_records(perfect, g)]) == pytest.approx(1.0)
    # одна точная рамка с высшим confidence и одна ложная ниже: полнота 0.5 при точности 1 -> AP около 0.5
    half = [{"cls": "corrosion", "xyxy": [0, 0, 100, 100], "conf": 0.9},
            {"cls": "corrosion", "xyxy": [400, 400, 500, 500], "conf": 0.5}]
    assert map5095([per_image_records(half, g)]) == pytest.approx(51 / 101, abs=1e-6)


def test_rare_class_gets_shared_threshold():
    gts = {f"i{k}": [{"cls": "corrosion", "xyxy": [0, 0, 10, 10]}] for k in range(6)}
    gts["f"] = [{"cls": "foreign_object", "xyxy": [0, 0, 10, 10]}]
    preds = {i: [{"cls": g[0]["cls"], "conf": 0.8, "xyxy": [0, 0, 10, 10]}] for i, g in gts.items()}
    preds["f"].append({"cls": "foreign_object", "conf": 0.6, "xyxy": [50, 50, 60, 60]})
    sel = select_thresholds(preds, gts)
    assert not sel["info"]["corrosion"]["shared_threshold"]
    assert sel["info"]["foreign_object"]["shared_threshold"]
    assert sel["high"]["foreign_object"] == sel["high"]["crack"]
    assert "_all" not in sel["high"] and "_all" not in sel["low"]


@pytest.mark.skipif(not (ROOT / "artifacts" / "weights" / "detector_best.pt").exists(), reason="no trained weights")
def test_end_to_end_json_contract():
    from src.inference import DefectAnalyzer
    an = DefectAnalyzer()
    rng = np.random.default_rng(1)
    img = Image.fromarray(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8))
    res = an.analyze(img, "noise")
    json.dumps(res)
    assert set(res) >= {"image_id", "size_wh", "status", "priority", "needs_review", "detections", "quality"}
    for d in res["detections"]:
        assert set(d) >= {"id", "bbox_xyxy", "class", "confidence", "severity", "severity_source", "reason"}
