import json

import cv2
import numpy as np
import pytest
import torch

from cardvision.classification.base import CardClassifier, TorchCardClassifier
from cardvision.classification.dataset import CardDataset
from cardvision.classification.models import build_model


class WrongShape(CardClassifier):
    def _predict(self, images):
        return np.zeros((len(images), 13), np.float32)


def _images(n=3):
    rng = np.random.default_rng(0)
    return [rng.integers(0, 256, (50 + i, 40, 3), np.uint8) for i in range(n)]


def _checkpoint(path, input_cfg=None, **model):
    cfg = {"model": {"name": "simple_cnn", "channels": [4, 8], **model}, "input": input_cfg or {}}
    net = build_model(cfg["model"])
    torch.save({"model": net.state_dict(), "config": cfg}, path)
    return path


@pytest.mark.parametrize("model", [{}, {"multihead": True}])
def test_probabilities(tmp_path, model):
    clf = TorchCardClassifier(_checkpoint(tmp_path / "m.pt", **model), device="cpu")
    images = _images()
    probs = clf.predict(images)
    assert probs.shape == (3, 52)
    np.testing.assert_allclose(probs.sum(1), 1, atol=1e-5)
    # wynik nie zależy od składu wsadu (model w trybie eval)
    np.testing.assert_allclose(clf.predict(images[1:2])[0], probs[1], atol=1e-5)


@pytest.mark.parametrize("input_cfg", [
    {"size": [160, 224], "normalization": "imagenet"},
    {"size": [96, 128], "normalization": "unit", "resize_mode": "letterbox"},
])
def test_preprocessing_same_as_in_training(tmp_path, input_cfg):
    image = _images(1)[0]
    cv2.imencode(".png", image)[1].tofile(tmp_path / "a.png")
    split = {"root": str(tmp_path), "splits": {"val": [{"file": "a.png", "label": "AS"}]}}
    (tmp_path / "split.json").write_text(json.dumps(split), encoding="utf-8")
    expected, _ = CardDataset(tmp_path / "split.json", "val", **input_cfg)[0]

    clf = TorchCardClassifier(_checkpoint(tmp_path / "m.pt", input_cfg), device="cpu")
    assert torch.equal(clf.to_tensor([image])[0], expected)


@pytest.mark.parametrize("model", [{}, {"multihead": True}])
def test_temperature(tmp_path, model):
    path, images = _checkpoint(tmp_path / "m.pt", **model), _images()
    raw = TorchCardClassifier(path, device="cpu").predict(images)
    sharp = TorchCardClassifier(path, device="cpu", temperature=0.5).predict(images)
    np.testing.assert_allclose(sharp, raw**2 / (raw**2).sum(1, keepdims=True), rtol=1e-3)
    assert (sharp.argmax(1) == raw.argmax(1)).all()
    with pytest.raises(ValueError, match="Temperatura"):
        TorchCardClassifier(path, device="cpu", temperature=0)


def test_empty_list(tmp_path):
    clf = TorchCardClassifier(_checkpoint(tmp_path / "m.pt"), device="cpu")
    assert clf.predict([]).shape == (0, 52)


def test_rejects_bad_input_and_output():
    with pytest.raises(ValueError, match="BGR"):
        WrongShape().predict([np.zeros((10, 10), np.uint8)])
    with pytest.raises(ValueError, match="52"):
        WrongShape().predict(_images(1))


def test_missing_weights(tmp_path):
    with pytest.raises(FileNotFoundError, match="wag klasyfikatora"):
        TorchCardClassifier(tmp_path / "brak.pt")
