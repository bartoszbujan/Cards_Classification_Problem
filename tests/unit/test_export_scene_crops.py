import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import export_scene_crops as script  # noqa: E402

from cardvision.geometry.rectify import RectifyConfig  # noqa: E402

CORNERS = [[100, 100], [200, 100], [200, 240], [100, 240]]


def test_jitter_is_proportional_to_card_and_repeatable():
    a = script.jitter_corners(CORNERS, 0.02, np.random.default_rng(1))
    b = script.jitter_corners(CORNERS, 0.02, np.random.default_rng(1))
    np.testing.assert_array_equal(a, b)
    assert 0 < np.abs(a - CORNERS).max() < 0.1 * np.hypot(100, 140)
    np.testing.assert_array_equal(script.jitter_corners(CORNERS, 0, np.random.default_rng(1)), CORNERS)


def test_crop_scene(tmp_path, monkeypatch):
    monkeypatch.setattr(script, "DATA", tmp_path)
    (tmp_path / "s" / "images").mkdir(parents=True)
    out = tmp_path / "out"
    out.mkdir()
    image = np.zeros((400, 400, 3), np.uint8)
    image[100:240, 100:200] = 255
    cv2.imencode(".png", image)[1].tofile(tmp_path / "s" / "images" / "a.png")
    card = {"label": "QH", "bbox": [100, 100, 200, 240], "corners": CORNERS, "visible": 0.5}
    scene = {"image": "a.png", "seed": 3, "cards": [card]}
    entries = script.crop_scene(tmp_path / "s", scene, out, RectifyConfig(), 0.0)
    assert entries == [{"file": "out/a_0.jpg", "label": "QH", "visible": 0.5, "rectified": True}]
    crop = cv2.imdecode(np.fromfile(tmp_path / "out" / "a_0.jpg", np.uint8), cv2.IMREAD_COLOR)
    assert crop.shape == (224, 160, 3) and crop[20:-20, 20:-20].min() > 240
    assert script.crop_scene(tmp_path / "s", {**scene, "cards": []}, out, RectifyConfig(), 0.0) == []


def test_merge_keeps_public_test_and_adds_scenes():
    public = {"dataset": "c", "version": "v1", "root": "data/raw/pub",
              "splits": {s: [{"file": f"{s}/a.jpg", "label": "AS", "group": 1}] for s in ("train", "val", "test")}}
    crop = {"file": "processed/x.jpg", "label": "KH", "visible": 0.4, "rectified": True}
    split = script.merge_splits(public, [crop, crop], [crop])
    assert split["images"] == {"train": 3, "val": 2, "test": 1}
    assert split["root"] == "data"
    assert split["splits"]["test"] == [{"file": "raw/pub/test/a.jpg", "label": "AS"}]
    json.dumps(split)
