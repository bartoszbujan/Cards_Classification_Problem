"""Nietypowe wejście: pipeline ma zwrócić czytelny wynik albo komunikat, nie wyjątek (F6-T7).

Klasyfikatorem jest mała niewytrenowana sieć, bo sprawdzana jest odporność, a nie trafność.
Wariant z YOLO jest pomijany, gdy brak wag detektora.
"""

import importlib.util
import json

import numpy as np
import pytest
import torch
import yaml

from cardvision.classification.models import build_model
from cardvision.config import build_pipeline, load_config
from cardvision.detection.yolo import YoloConfig
from cardvision.io.writers import CSV_FIELDS, draw_result, write_image
from cardvision.pipeline.checks import WARN_NO_CARDS
from cardvision.utils.experiment import REPO_ROOT

IMAGES = {
    "czarny": np.zeros((300, 400, 3), np.uint8),
    "biały": np.full((300, 400, 3), 255, np.uint8),
    "1x1 czarny": np.zeros((1, 1, 3), np.uint8),
    "1x1 biały": np.full((1, 1, 3), 255, np.uint8),
    "jeden wiersz": np.full((1, 400, 3), 200, np.uint8),
    "jedna kolumna": np.full((400, 1, 3), 200, np.uint8),
}


def make_config(directory, detector):
    cfg = {"model": {"name": "simple_cnn", "channels": [4, 8]}}
    weights = directory / "simple_cnn.pt"
    torch.save({"model": build_model(cfg["model"]).state_dict(), "config": cfg}, weights)
    path = directory / "pipeline.yaml"
    path.write_text(yaml.safe_dump({
        "detector": {"name": detector},
        "classifier": {"name": "simple_cnn", "weights": str(weights)}}), encoding="utf-8")
    return path


@pytest.fixture(scope="module", params=["yolo_corners", "yolo", "contour"])
def pipeline(request, tmp_path_factory):
    config = load_config(make_config(tmp_path_factory.mktemp("model"), request.param))
    if isinstance(config.detector_config, YoloConfig):
        weights = config.detector_config.weights_path
        if not weights.is_file():
            pytest.skip(f"brak wag: {weights.name}")
    return build_pipeline(config)


@pytest.fixture
def predict(tmp_path):
    """Uruchamia predict.py z detektorem konturowym; zwraca kod wyjścia i katalog wyników."""
    spec = importlib.util.spec_from_file_location("predict", REPO_ROOT / "scripts" / "predict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config, out = make_config(tmp_path, "contour"), tmp_path / "out"

    def run(path):
        return module.main(["--input", str(path), "--config", str(config),
                            "--output", str(out)]), out
    return run


@pytest.mark.parametrize("name", IMAGES)
def test_image_without_cards(pipeline, name):
    image = IMAGES[name]
    result = pipeline.process(image)
    assert result.cards == () and result.warnings == (WARN_NO_CARDS,)
    assert result.image_size == (image.shape[1], image.shape[0])
    assert json.loads(result.to_json())["cards"] == []
    np.testing.assert_array_equal(draw_result(image, result), image)


def test_noise(pipeline):
    # na szumie fałszywa detekcja jest dopuszczalna, wyjątek nie
    image = np.random.default_rng(0).integers(0, 256, (300, 400, 3), np.uint8)
    result = pipeline.process(image)
    result.to_json()
    assert draw_result(image, result).shape == image.shape


@pytest.mark.parametrize("name", ["czarny", "1x1 czarny"])
def test_script_without_cards(predict, tmp_path, capsys, name):
    code, out = predict(write_image(tmp_path / "in" / "a.png", IMAGES[name]))
    assert code == 0 and "kart 0" in capsys.readouterr().out
    assert json.loads((out / "results.json").read_text(encoding="utf-8"))[0]["cards"] == []
    assert (out / "results.csv").read_text(encoding="utf-8-sig").strip() == ",".join(CSV_FIELDS)


@pytest.mark.parametrize("keep", [0, 200, 0.5], ids=["pusty", "sam nagłówek", "ucięty"])
def test_script_with_damaged_file(predict, fixtures_dir, tmp_path, capsys, caplog, keep):
    data = (fixtures_dir / "four_cards.jpg").read_bytes()
    path = tmp_path / "uszkodzony.jpg"
    path.write_bytes(data[:int(keep * len(data)) if isinstance(keep, float) else keep])
    code, out = predict(path)
    assert code == 1 and "nie udało się odczytać" in capsys.readouterr().err
    assert "uszkodzony.jpg" in caplog.text
    assert not (out / "results.json").exists()


def test_script_with_unsupported_format(predict, tmp_path, capsys):
    path = tmp_path / "zdjecie.heic"
    path.write_bytes(b"x")
    code, _ = predict(path)
    assert code == 2 and ".heic" in capsys.readouterr().err
