from pathlib import Path

import pytest
import torch
import yaml

from cardvision.classification.models import SimpleCNN, count_parameters

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_simple_cnn_output_shape():
    model = SimpleCNN().eval()
    with torch.no_grad():
        out = model(torch.randn(4, 3, 224, 160))
    assert out.shape == (4, 52)


@pytest.mark.parametrize("hw", [(64, 46), (128, 91), (320, 229)])
def test_simple_cnn_other_resolutions(hw):
    # rozdzielczości z E8 - global average pooling usuwa zależność od rozmiaru wejścia
    model = SimpleCNN().eval()
    with torch.no_grad():
        assert model(torch.randn(2, 3, *hw)).shape == (2, 52)


def test_simple_cnn_features_and_head():
    model = SimpleCNN(num_classes=13, channels=(8, 16), dropout=0.0).eval()
    x = torch.randn(3, 3, 224, 160)
    with torch.no_grad():
        feats = model.features(x)
        assert feats.shape == (3, model.feature_dim) == (3, 16)
        assert torch.allclose(model.classifier(feats), model(x))


def test_parameter_count():
    model = SimpleCNN()
    # konwolucje 3x3 bez biasu, BatchNorm (2 parametry na kanał), warstwa liniowa 256 -> 52
    convs = 3 * 3 * (3 * 32 + 32 * 64 + 64 * 128 + 128 * 256)
    bn = 2 * (32 + 64 + 128 + 256)
    linear = 256 * 52 + 52
    assert count_parameters(model) == convs + bn + linear
    assert 100_000 < count_parameters(model) < 1_000_000   # „setki tysięcy” z sekcji 8.2


def test_count_trainable_only():
    model = SimpleCNN()
    for p in model.features.parameters():
        p.requires_grad = False
    assert count_parameters(model, trainable_only=True) == 256 * 52 + 52


def test_backward_pass():
    model = SimpleCNN()
    loss = model(torch.randn(2, 3, 224, 160)).sum()
    loss.backward()
    assert all(p.grad is not None for p in model.parameters())


def test_config_matches_model():
    cfg = yaml.safe_load((REPO_ROOT / "configs/classifier/simple_cnn.yaml").read_text(encoding="utf-8"))
    m = cfg["model"]
    assert m["name"] == "simple_cnn"
    model = SimpleCNN(m["num_classes"], tuple(m["channels"]), m["dropout"])
    w, h = cfg["input"]["size"]
    assert model.eval()(torch.randn(1, 3, h, w)).shape == (1, 52)


def test_rejects_empty_channels():
    with pytest.raises(ValueError):
        SimpleCNN(channels=())
