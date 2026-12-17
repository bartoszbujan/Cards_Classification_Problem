from pathlib import Path

import pytest
import torch
import torchvision.models as tvm
import yaml

from cardvision.classification.models import (
    SimpleCNN,
    build_model,
    count_parameters,
    mobilenet_v3_small,
    resnet18,
)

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


# Modele pretrenowane budowane bez pobierania wag - architektura jest ta sama,
# wczytanie wag ImageNet sprawdza osobny test pomijany bez lokalnej kopii.
PRETRAINED = {"resnet18": (resnet18, 512), "mobilenet_v3_small": (mobilenet_v3_small, 1024)}


def _has_cached_weights(weights) -> bool:
    return (Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name).is_file()


@pytest.mark.parametrize("name", PRETRAINED)
def test_pretrained_output_shape(name):
    factory, feature_dim = PRETRAINED[name]
    model = factory(pretrained=False).eval()
    assert model.feature_dim == feature_dim
    with torch.no_grad():
        assert model(torch.randn(2, 3, 224, 160)).shape == (2, 52)
        assert model.features(torch.randn(2, 3, 224, 160)).shape == (2, feature_dim)


@pytest.mark.parametrize("name", PRETRAINED)
def test_freeze_backbone(name):
    model = PRETRAINED[name][0](pretrained=False)
    model.freeze_backbone()
    assert not any(p.requires_grad for p in model.features.parameters())
    assert all(p.requires_grad for p in model.classifier.parameters())
    assert count_parameters(model, trainable_only=True) == PRETRAINED[name][1] * 52 + 52

    model.train()
    assert model.training and model.classifier.training
    assert not any(m.training for m in model.features.modules())

    model.freeze_backbone(False)
    assert all(p.requires_grad for p in model.parameters())
    assert all(m.training for m in model.features.modules())


def test_frozen_batchnorm_stats_unchanged():
    model = resnet18(pretrained=False)
    model.freeze_backbone()
    model.train()
    bn = model.features.bn1
    before = bn.running_mean.clone()
    model(torch.randn(4, 3, 224, 160) * 5 + 3)
    assert torch.equal(bn.running_mean, before)


def test_frozen_backbone_gets_no_gradients():
    model = mobilenet_v3_small(pretrained=False)
    model.freeze_backbone()
    model(torch.randn(2, 3, 224, 160)).sum().backward()
    assert all(p.grad is None for p in model.features.parameters())
    assert all(p.grad is not None for p in model.classifier.parameters())


@pytest.mark.parametrize("file", ["simple_cnn.yaml", "resnet18.yaml", "mobilenetv3.yaml"])
def test_build_model_from_config(file):
    cfg = yaml.safe_load((REPO_ROOT / "configs/classifier" / file).read_text(encoding="utf-8"))
    model_cfg = dict(cfg["model"])
    if "pretrained" in model_cfg:
        model_cfg["pretrained"] = False
    model = build_model(model_cfg).eval()
    w, h = cfg["input"]["size"]
    with torch.no_grad():
        assert model(torch.randn(1, 3, h, w)).shape == (1, 52)


def test_build_model_freeze_and_errors():
    model = build_model({"name": "resnet18", "pretrained": False, "freeze_backbone": True})
    assert model.backbone_frozen
    with pytest.raises(ValueError, match="Nieznany model"):
        build_model({"name": "vgg16"})
    with pytest.raises(TypeError):
        build_model({"name": "simple_cnn", "pretrained": True})


@pytest.mark.parametrize("name,weights", [
    ("resnet18", tvm.ResNet18_Weights.IMAGENET1K_V1),
    ("mobilenet_v3_small", tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
])
def test_imagenet_weights_loaded(name, weights):
    if not _has_cached_weights(weights):
        pytest.skip("brak lokalnej kopii wag ImageNet")
    model = PRETRAINED[name][0](pretrained=True)
    reference = weights.get_state_dict(progress=False)
    first = next(iter(model.features.state_dict()))
    assert torch.equal(model.features.state_dict()[first], reference[first])
