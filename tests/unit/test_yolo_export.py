import json

import numpy as np
import pytest
import yaml
from PIL import Image

from cardvision.datasets.index import Box
from cardvision.datasets.yolo_export import (
    check_against_split,
    export_single_class,
    format_label,
    label_path_for,
)


def _img(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((20, 20, 3), np.uint8)).save(path)


def _label(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "raw"
    # podział autora (train/valid/test) celowo różni się od podziału docelowego
    _img(root / "train/images/a.jpg")
    _label(root / "train/labels/a.txt", "39 0.2 0.3 0.1 0.2\n15 0.6 0.7 0.3 0.4\n")
    _img(root / "valid/images/b.jpg")
    _label(root / "valid/labels/b.txt", "7 0.5 0.5 0.2 0.2\n")
    _img(root / "test/images/c.jpg")
    _label(root / "test/labels/c.txt", "")
    split = {
        "version": "v1",
        "images": {"train": 1, "val": 1, "test": 1},
        "boxes": {"train": 1, "val": 0, "test": 2},
        "splits": {
            "train": [{"file": "valid/images/b.jpg"}],
            "val": [{"file": "test/images/c.jpg"}],
            "test": [{"file": "train/images/a.jpg"}],
        },
    }
    split_file = tmp_path / "detection_v1.json"
    split_file.write_text(json.dumps(split))
    return root, split_file


def test_export_maps_all_classes_to_zero_and_follows_split(source, tmp_path):
    root, split_file = source
    out = tmp_path / "out"
    summary = export_single_class(split_file, root, out)

    assert (out / "images/test/a.jpg").exists()
    assert (out / "images/train/b.jpg").exists()
    assert (out / "images/val/c.jpg").exists()
    lines = (out / "labels/test/a.txt").read_text().splitlines()
    assert lines == ["0 0.200000 0.300000 0.100000 0.200000",
                     "0 0.600000 0.700000 0.300000 0.400000"]
    assert (out / "labels/val/c.txt").read_text() == ""
    assert summary.images == {"train": 1, "val": 1, "test": 1}
    assert summary.boxes == {"train": 1, "val": 0, "test": 2}
    assert check_against_split(summary, split_file) == []


def test_dataset_yaml_has_single_class(source, tmp_path):
    root, split_file = source
    out = tmp_path / "out"
    export_single_class(split_file, root, out)
    cfg = yaml.safe_load((out / "dataset.yaml").read_text(encoding="utf-8"))
    assert cfg["nc"] == 1 and cfg["names"] == ["card"]
    assert cfg["val"] == "images/val"
    assert cfg["path"] == out.resolve().as_posix()


def test_export_removes_stale_files(source, tmp_path):
    root, split_file = source
    out = tmp_path / "out"
    _img(out / "images/train/stary.jpg")
    export_single_class(split_file, root, out)
    assert not (out / "images/train/stary.jpg").exists()


def test_check_against_split_reports_mismatch(source, tmp_path):
    root, split_file = source
    summary = export_single_class(split_file, root, tmp_path / "out")
    summary.boxes["test"] = 5
    assert check_against_split(summary, split_file) == ["test/boxes: oczekiwano 2, jest 5"]


def test_unreadable_label_line_is_an_error(source, tmp_path):
    root, split_file = source
    _label(root / "valid/labels/b.txt", "7 0.5 0.5\n")
    with pytest.raises(ValueError):
        export_single_class(split_file, root, tmp_path / "out")


def test_label_helpers():
    assert label_path_for("valid/images/x.y.jpg") == "valid/labels/x.y.txt"
    with pytest.raises(ValueError):
        label_path_for("x.jpg")
    assert format_label((Box(12, 0.5, 0.5, 0.25, 0.125),)) == "0 0.500000 0.500000 0.250000 0.125000\n"
