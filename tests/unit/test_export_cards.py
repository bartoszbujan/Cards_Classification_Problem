import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

import export_cards as script  # noqa: E402

from cardvision.labels import card_to_index  # noqa: E402

SCENE = {"image": "a.jpg", "cards": [{"label": "QH", "bbox": [100, 200, 300, 500]},
                                     {"label": "10S", "bbox": [0, 0, 100, 100]}]}


def test_scene_lines():
    rows = [[float(v) for v in line.split()] for line in script.scene_lines(SCENE, 1000).splitlines()]
    np.testing.assert_allclose(rows, [[card_to_index("QH"), .2, .35, .2, .3],
                                      [card_to_index("10S"), .05, .05, .1, .1]])
    assert script.scene_lines({"cards": []}, 1000) == ""


def test_export_scenes_and_comparison(tmp_path):
    source = tmp_path / "v"
    (source / "images").mkdir(parents=True)
    (source / "images" / "a.jpg").write_bytes(b"x")
    (source / "scenes.jsonl").write_text(json.dumps(SCENE) + "\n", encoding="utf-8")
    assert script.export_scenes(source, tmp_path / "out", 1000) == 1
    reference = tmp_path / "ref"
    reference.mkdir()
    (reference / "a.txt").write_text("0 .2 .35 .2 .3\n0 .05 .05 .1 .1\n", encoding="utf-8")
    n, classes = script.compare_boxes(tmp_path / "out" / "labels", reference)
    assert n == 2 and classes == {"QH": 1, "10S": 1}
    (reference / "a.txt").write_text("0 .2 .35 .2 .3\n0 .05 .05 .1 .2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        script.compare_boxes(tmp_path / "out" / "labels", reference)
