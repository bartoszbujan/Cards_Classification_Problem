"""Modele klasyfikatora kart (sekcja 8.2 planu).

Każdy model ma ``features`` (obraz -> wektor cech o długości ``feature_dim``)
i ``classifier`` (cechy -> logity). Wariant z dwiema głowami (F4-T6) podmienia
tylko część ``classifier``, a zamrożenie (E2) dotyczy tylko ``features``.
"""

from __future__ import annotations

from typing import Any

import torch
import torchvision.models as tvm
from torch import nn

from cardvision.labels import NUM_CLASSES


class CardClassifier(nn.Module):
    """Wspólna baza: kręgosłup ``features`` + głowa ``classifier``, opcjonalne zamrożenie."""

    def __init__(self, features: nn.Module, feature_dim: int, num_classes: int, dropout: float):
        super().__init__()
        self.features = features
        self.feature_dim = feature_dim
        self.classifier = (nn.Sequential(nn.Dropout(dropout), nn.Linear(feature_dim, num_classes))
                           if dropout > 0 else nn.Linear(feature_dim, num_classes))
        self.backbone_frozen = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    def freeze_backbone(self, frozen: bool = True) -> None:
        """Wyłącza (lub przywraca) uczenie kręgosłupa - wariant (b) w E2, etap warm-up z 8.3."""
        self.backbone_frozen = frozen
        for p in self.features.parameters():
            p.requires_grad = not frozen
        self.train(self.training)

    def train(self, mode: bool = True) -> CardClassifier:
        super().train(mode)
        # zamrożony kręgosłup zostaje w trybie eval: inaczej BatchNorm dalej aktualizowałby
        # statystyki z ImageNetu na naszych danych, mimo wyłączonych gradientów
        if self.backbone_frozen:
            self.features.eval()
        return self


def _conv_block(c_in: int, c_out: int) -> list[nn.Module]:
    # bez biasu - BatchNorm i tak dodaje przesunięcie
    return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True)]


class SimpleCNN(CardClassifier):
    """Własna sieć bazowa do E1 i E2: cztery bloki Conv-BN-ReLU, global average pooling.

    Pierwsze trzy bloki kończą się MaxPool(2), ostatni uśrednianiem po całej mapie,
    więc sieć działa dla dowolnej rozdzielczości wejścia (E8).
    """

    def __init__(self, num_classes: int = NUM_CLASSES,
                 channels: tuple[int, ...] = (32, 64, 128, 256), dropout: float = 0.4):
        if len(channels) < 1:
            raise ValueError("SimpleCNN potrzebuje co najmniej jednego bloku")
        layers: list[nn.Module] = []
        c_in = 3
        for i, c_out in enumerate(channels):
            layers += _conv_block(c_in, c_out)
            layers.append(nn.MaxPool2d(2) if i < len(channels) - 1 else nn.AdaptiveAvgPool2d(1))
            c_in = c_out
        super().__init__(nn.Sequential(*layers, nn.Flatten()), c_in, num_classes, dropout)


def resnet18(num_classes: int = NUM_CLASSES, pretrained: bool = True,
             dropout: float = 0.0) -> CardClassifier:
    """ResNet18; warstwa ``fc`` z ImageNetu zastąpiona głową na ``num_classes`` wyjść."""
    net = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    feature_dim = net.fc.in_features
    net.fc = nn.Identity()
    return CardClassifier(net, feature_dim, num_classes, dropout)


def mobilenet_v3_small(num_classes: int = NUM_CLASSES, pretrained: bool = True,
                       dropout: float = 0.0) -> CardClassifier:
    """MobileNetV3-Small; podmieniona tylko ostatnia warstwa liniowa.

    Warstwa 576 -> 1024 z Hardswish i Dropout 0,2 jest częścią sieci z ImageNetu,
    więc zostaje w kręgosłupie i przy zamrożeniu też nie jest uczona.
    """
    net = tvm.mobilenet_v3_small(
        weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    feature_dim = net.classifier[-1].in_features
    net.classifier[-1] = nn.Identity()
    return CardClassifier(net, feature_dim, num_classes, dropout)


MODELS = {"simple_cnn": SimpleCNN, "resnet18": resnet18, "mobilenet_v3_small": mobilenet_v3_small}


def build_model(cfg: dict[str, Any]) -> CardClassifier:
    """Model z sekcji ``model`` konfiguracji; ``name`` wybiera architekturę."""
    cfg = dict(cfg)
    name = cfg.pop("name", None)
    if name not in MODELS:
        raise ValueError(f"Nieznany model {name!r}; dostępne: {sorted(MODELS)}")
    freeze = cfg.pop("freeze_backbone", False)
    if "channels" in cfg:
        cfg["channels"] = tuple(cfg["channels"])
    model = MODELS[name](**cfg)
    if freeze:
        model.freeze_backbone(True)
    return model


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Liczba parametrów modelu - wartość do tabel w pracy, zamiast przybliżeń z planu."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
