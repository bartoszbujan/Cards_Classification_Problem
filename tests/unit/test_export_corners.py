"""Testy eksportu narożników do treningu detektora (F7-T12)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("export_corners", REPO_ROOT / "scripts" / "export_corners.py")
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

# karta obrócona o 180 stopni: pierwszy narożnik ze sceny leży na dole po prawej
CARD = {"corners": [[300, 400], [200, 400], [200, 260], [300, 260]], "bbox": [200, 260, 300, 400]}


def test_scene_lines_use_the_same_corner_order_as_rectification():
    values = [float(v) for v in script.scene_lines({"cards": [CARD]}, 1000).split()]
    np.testing.assert_allclose(values, [0, .25, .33, .1, .14, .2, .26, .3, .26, .3, .4, .2, .4])


def test_corner_outside_frame_is_clipped():
    card = {"corners": [[-1, 0], [100, 0], [100, 140], [-1, 140]], "bbox": [0, 0, 100, 140]}
    values = [float(v) for v in script.scene_lines({"cards": [card]}, 1000).split()]
    assert min(values) == 0


def test_real_boxes_have_missing_corners():
    fields = script.box_lines("0 0.5 0.5 0.2 0.3\n\n").split()
    assert fields[:5] == ["0", "0.5", "0.5", "0.2", "0.3"]
    assert len(fields) == 13 and all(-0.01 <= float(v) < 0 for v in fields[5:])


def test_export_scenes(tmp_path):
    source = tmp_path / "v"
    (source / "images").mkdir(parents=True)
    (source / "images" / "a.jpg").write_bytes(b"x")
    (source / "scenes.jsonl").write_text(json.dumps({"image": "a.jpg", "cards": [CARD, CARD]}) + "\n")
    assert script.export_scenes(source, tmp_path / "out") == 1
    assert (tmp_path / "out" / "images" / "a.jpg").read_bytes() == b"x"
    assert len((tmp_path / "out" / "labels" / "a.txt").read_text().splitlines()) == 2
