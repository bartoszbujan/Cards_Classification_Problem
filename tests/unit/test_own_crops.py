"""Testy wycinków kart z własnych zdjęć (F7-T8)."""

from __future__ import annotations

import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

from cardvision.classification.dataset import CardDataset
from cardvision.datasets.annotations import CardAnnotation, write_annotations
from cardvision.datasets.own_crops import FIELDS, make_crops
from cardvision.datasets.own_index import OwnPhoto
from cardvision.io.image_source import read_image
from cardvision.preprocessing.quality import WARN_BLUR, WARN_DARK

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "build_own_crops", REPO_ROOT / "scripts" / "build_own_crops.py")
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

SIZE = (900, 700)
FOCAL = 600.0


def rectangle(card: str, x: float, y: float, w: float = 252, h: float = 352) -> CardAnnotation:
    return CardAnnotation(card, ((x, y), (x + w, y), (x + w, y + h), (x, y + h)))


def make_photo(cards) -> OwnPhoto:
    return OwnPhoto("S01_U01.jpg", "S01", "U01", "grid", tuple(cards), SIZE, FOCAL, (63.0, 88.0))


def noise() -> np.ndarray:
    return np.random.default_rng(0).integers(0, 256, (SIZE[1], SIZE[0], 3), np.uint8)


def test_crop_has_card_pixels_and_description():
    image = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    image[100:452, 50:302] = (0, 0, 255)
    image[100:276, 50:176] = (255, 0, 0)   # lewa górna ćwiartka karty
    [(row, crop)] = make_crops(make_photo(["AS"]), image, [rectangle("AS", 50, 100)])
    assert list(row) == FIELDS
    assert row["file"] == "S01/U01_AS.png"
    assert (row["photo"], row["session_id"], row["layout_id"], row["card"]) == (
        "S01_U01.jpg", "S01", "U01", "AS")
    assert crop.shape == (224, 160, 3)
    assert crop[50, 40].tolist() == [255, 0, 0]
    assert crop[180, 120].tolist() == [0, 0, 255]


def test_covered_card_keeps_label_and_visible_part():
    cards = [rectangle("AS", 50, 100), rectangle("KH", 176, 100)]
    rows = [row for row, _ in make_crops(make_photo(["AS", "KH"]), noise(), cards)]
    assert [r["card"] for r in rows] == ["AS", "KH"]
    assert float(rows[0]["visible"]) == pytest.approx(0.5, abs=0.01)
    assert float(rows[1]["visible"]) == 1


def test_poor_crops_are_marked_not_dropped():
    sharp = np.full((SIZE[1], SIZE[0], 3), 255, np.uint8)
    for x in range(80, 300, 60):
        sharp[140:420, x:x + 30] = 0
    blurred = cv2.GaussianBlur(sharp, (0, 0), 15)
    cards = [rectangle("AS", 50, 100)]
    result = [make_crops(make_photo(["AS"]), image, cards)[0][0]["warnings"]
              for image in (sharp, blurred, sharp // 5)]
    assert result == ["", WARN_BLUR, WARN_DARK]


def test_wrong_image_size_is_rejected():
    with pytest.raises(ValueError, match="rozmiar"):
        make_crops(make_photo(["AS"]), noise()[:-1], [rectangle("AS", 50, 100)])


@pytest.fixture
def source(tmp_path):
    def table(name, header, *rows):
        (tmp_path / name).write_text("\n".join([header, *rows]) + "\n", encoding="utf-8")

    table("sessions.csv", "session_id,deck", "S01,Bicycle")
    table("layouts.csv", "layout_id,arrangement,card", "U01,grid,AS", "U01,grid,KH")
    table("photos.csv", "file,session_id,layout_id,width,height,focal_35mm",
          "S01_U01.jpg,S01,U01,900,700,26")
    write_annotations({"S01_U01.jpg": [rectangle("AS", 50, 100), rectangle("KH", 500, 100)]},
                      tmp_path / "annotations.csv")
    (tmp_path / "images").mkdir()
    cv2.imwrite(str(tmp_path / "images" / "S01_U01.jpg"), noise())
    return tmp_path


def build(root: Path, **kwargs):
    return script.build_crops(root, root / "images", root / "crops", root / "crops.csv", **kwargs)


def test_repeated_build_gives_the_same_files(source):
    build(source)
    files = [source / "crops.csv", *sorted(source.glob("crops/*/*.png"))]
    before = [f.read_bytes() for f in files]
    assert len(files) == 3
    with pytest.raises(FileExistsError):
        build(source)
    build(source, overwrite=True)
    assert [f.read_bytes() for f in files] == before


def test_incomplete_annotations_stop_the_build(source):
    write_annotations({"S01_U01.jpg": [rectangle("AS", 50, 100)]}, source / "annotations.csv")
    with pytest.raises(ValueError, match="brak kart KH"):
        build(source)
    assert not (source / "crops").exists()


def test_classifier_dataset_reads_crops_unchanged(source):
    rows = build(source)
    split = source / "split.json"
    split.write_text(json.dumps({"root": str(source / "crops"), "splits": {
        "test": [{"file": r["file"], "label": r["card"]} for r in rows]}}), encoding="utf-8")
    dataset = CardDataset(split, "test")
    assert dataset.cards == ["AS", "KH"]
    saved = read_image(source / "crops" / rows[0]["file"])
    assert np.array_equal(dataset.load_image(0), saved[:, :, ::-1])


def test_repository_list_matches_annotations():
    metadata = REPO_ROOT / "data" / "metadata"
    with (metadata / "crops.csv").open(encoding="utf-8", newline="") as f:
        crops = list(csv.DictReader(f))
    with (metadata / "annotations.csv").open(encoding="utf-8", newline="") as f:
        annotated = [(r["file"], r["card"], bool(r["approx"])) for r in csv.DictReader(f)]
    assert sorted((r["photo"], r["card"], float(r["visible"]) < 1) for r in crops) == sorted(annotated)
    assert len({r["file"] for r in crops}) == len(crops) == 644
    whole = Counter(r["card"] for r in crops if float(r["visible"]) == 1)
    assert len(whole) == 52 and min(whole.values()) >= 10
