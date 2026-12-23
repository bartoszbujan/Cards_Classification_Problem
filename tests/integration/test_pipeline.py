"""Cała ścieżka: plik ze zdjęciem i konfiguracja YAML -> rozpoznane karty (F6-T6).

Wersja z prawdziwymi wagami sprawdza rozpoznane karty i jest pomijana, gdy wag nie ma
w ``models/``. Wersja z detektorem konturowym i małą, niewytrenowaną siecią działa zawsze,
więc sprawdza położenie kart i strukturę wyniku, ale nie ich wartości.
"""

import csv
import importlib.util
import json

import numpy as np
import pytest
import torch
import yaml

from cardvision.classification.models import build_model
from cardvision.config import build_pipeline, load_config
from cardvision.detection.yolo import YoloConfig
from cardvision.io.image_source import read_image
from cardvision.labels import CARDS
from cardvision.pipeline.result import CardStatus
from cardvision.utils.experiment import REPO_ROOT

DEFAULT = REPO_ROOT / "configs" / "pipeline" / "default.yaml"
STAGES = ["detekcja", "prostowanie", "jakość", "klasyfikacja"]
# środki kart na zdjęciu four_cards.jpg jako ułamek szerokości i wysokości
CENTERS = {"KD": (0.26, 0.33), "2C": (0.70, 0.32), "JH": (0.27, 0.60), "7H": (0.70, 0.59)}


@pytest.fixture
def photo(fixtures_dir):
    return fixtures_dir / "four_cards.jpg"


def write_config(path, **sections):
    data = {**yaml.safe_load(DEFAULT.read_text(encoding="utf-8")), **sections}
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


@pytest.fixture
def untrained_config(tmp_path):
    cfg = {"model": {"name": "simple_cnn", "channels": [4, 8]}}
    torch.manual_seed(0)
    weights = tmp_path / "simple_cnn.pt"
    torch.save({"model": build_model(cfg["model"]).state_dict(), "config": cfg}, weights)
    return write_config(tmp_path / "pipeline.yaml", device="cpu", detector={"name": "contour"},
                        classifier={"name": "simple_cnn", "weights": str(weights)})


def nearest_card(card, image_size):
    """Karta z CENTERS leżąca w miejscu rozpoznania."""
    x0, y0, x1, y1 = card.bbox
    center = np.array([(x0 + x1) / 2, (y0 + y1) / 2]) / image_size
    name = min(CENTERS, key=lambda k: np.linalg.norm(center - CENTERS[k]))
    assert np.linalg.norm(center - CENTERS[name]) < 0.05
    return name


def check_contract(result, image):
    h, w = image.shape[:2]
    assert result.image_size == (w, h)
    assert list(result.times_ms) == STAGES
    assert sorted(nearest_card(c, (w, h)) for c in result.cards) == sorted(CENTERS)
    for card in result.cards:
        x0, y0, x1, y1 = card.bbox
        assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
        assert card.card in CARDS and len(card.top_k) == 3
        assert 0 < card.confidence <= 1
        assert card.rectified and card.corners.shape == (4, 2)
        assert card.status in (CardStatus.CERTAIN, CardStatus.UNCERTAIN)
        assert (card.recognized is None) == (card.status is CardStatus.UNCERTAIN)
    assert json.loads(result.to_json())["cards"][0]["card"] == result.cards[0].recognized


def test_untrained_model(untrained_config, photo):
    image = read_image(photo)
    check_contract(build_pipeline(load_config(untrained_config)).process(image), image)


def test_predict_script(untrained_config, photo, tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("predict", REPO_ROOT / "scripts" / "predict.py")
    predict = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(predict)
    out = tmp_path / "wyniki"
    assert predict.main(["--input", str(photo), "--config", str(untrained_config),
                         "--output", str(out)]) == 0
    assert "kart 4" in capsys.readouterr().out
    assert len(json.loads((out / "results.json").read_text(encoding="utf-8"))[0]["cards"]) == 4
    with (out / "results.csv").open(encoding="utf-8-sig", newline="") as f:
        assert len(list(csv.DictReader(f))) == 4
    image = read_image(photo)
    annotated = read_image(out / "images" / photo.name)
    assert annotated.shape == image.shape and (annotated != image).any()


@pytest.mark.parametrize("detector", ["yolo_corners", "yolo", "contour"])
def test_trained_models(detector, photo, tmp_path):
    config = load_config(write_config(tmp_path / "pipeline.yaml", detector={"name": detector}))
    needed = [REPO_ROOT / config.classifier_weights]
    if isinstance(config.detector_config, YoloConfig):
        needed.append(config.detector_config.weights_path)
    missing = [p.name for p in needed if not p.is_file()]
    if missing:
        pytest.skip(f"brak wag: {', '.join(missing)}")

    image = read_image(photo)
    result = build_pipeline(config).process(image)
    check_contract(result, image)
    # karta rozpoznana poprawnie i we właściwym miejscu
    assert all(c.card == nearest_card(c, result.image_size) for c in result.cards)
