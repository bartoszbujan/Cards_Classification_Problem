"""Modele klasyfikatora kart (sekcja 8.2 planu).

Każdy model ma ``features`` (obraz -> wektor cech o długości ``feature_dim``)
i ``classifier`` (cechy -> logity). Wariant z dwiema głowami (F4-T6) ma inną
głowę na tym samym kręgosłupie, a zamrożenie (E2) dotyczy tylko ``features``.
"""

from __future__ import annotations

import inspect
from typing import Any

import torch
import torchvision.models as tvm
from torch import nn

from cardvision.labels import NUM_CLASSES, NUM_RANKS, NUM_SUITS


def linear_head(feature_dim: int, num_classes: int, dropout: float = 0.0) -> nn.Module:
    if dropout > 0:
        return nn.Sequential(nn.Dropout(dropout), nn.Linear(feature_dim, num_classes))
    return nn.Linear(feature_dim, num_classes)


class CardNet(nn.Module):
    """Wspólna baza: kręgosłup ``features`` + głowa ``classifier``, opcjonalne zamrożenie."""

    def __init__(self, features: nn.Module, feature_dim: int, classifier: nn.Module):
        super().__init__()
        self.features = features
        self.feature_dim = feature_dim
        self.classifier = classifier
        self.backbone_frozen = False

    def forward(self, x: torch.Tensor):
        return self.classifier(self.features(x))

    def freeze_backbone(self, frozen: bool = True) -> None:
        """Wyłącza (lub przywraca) uczenie kręgosłupa - wariant (b) w E2, etap warm-up z 8.3."""
        self.backbone_frozen = frozen
        for p in self.features.parameters():
            p.requires_grad = not frozen
        self.train(self.training)

    def train(self, mode: bool = True) -> CardNet:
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


class SimpleCNN(CardNet):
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
        super().__init__(nn.Sequential(*layers, nn.Flatten()), c_in,
                         linear_head(c_in, num_classes, dropout))


def resnet18(num_classes: int = NUM_CLASSES, pretrained: bool = True,
             dropout: float = 0.0) -> CardNet:
    """ResNet18; warstwa ``fc`` z ImageNetu zastąpiona głową na ``num_classes`` wyjść."""
    net = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    feature_dim = net.fc.in_features
    net.fc = nn.Identity()
    return CardNet(net, feature_dim, linear_head(feature_dim, num_classes, dropout))


def mobilenet_v3_small(num_classes: int = NUM_CLASSES, pretrained: bool = True,
                       dropout: float = 0.0) -> CardNet:
    """MobileNetV3-Small; podmieniona tylko ostatnia warstwa liniowa.

    Warstwa 576 -> 1024 z Hardswish i Dropout 0,2 jest częścią sieci z ImageNetu,
    więc zostaje w kręgosłupie i przy zamrożeniu też nie jest uczona.
    """
    net = tvm.mobilenet_v3_small(
        weights=tvm.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None)
    feature_dim = net.classifier[-1].in_features
    net.classifier[-1] = nn.Identity()
    return CardNet(net, feature_dim, linear_head(feature_dim, num_classes, dropout))


class RankSuitHead(nn.Module):
    """Dwie głowy na wspólnym wektorze cech: figura (13 wyjść) i kolor (4 wyjścia)."""

    def __init__(self, feature_dim: int, dropout: float = 0.0):
        super().__init__()
        # jedna maska dropoutu dla obu głów - obie widzą te same cechy
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.rank = nn.Linear(feature_dim, NUM_RANKS)
        self.suit = nn.Linear(feature_dim, NUM_SUITS)

    def forward(self, f: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        f = self.dropout(f)
        return self.rank(f), self.suit(f)


class MultiHeadClassifier(CardNet):
    """Wariant C w E3: wspólny kręgosłup, osobne głowy figury i koloru.

    ``forward`` zwraca parę logitów ``([B, 13], [B, 4])``; kartę składa ``predict_cards``.
    """

    def __init__(self, features: nn.Module, feature_dim: int, dropout: float = 0.0):
        super().__init__(features, feature_dim, RankSuitHead(feature_dim, dropout))

    @classmethod
    def from_model(cls, model: CardNet, dropout: float = 0.0) -> MultiHeadClassifier:
        """Kręgosłup istniejącego modelu z głowami figury i koloru zamiast głowy 52-klasowej."""
        return cls(model.features, model.feature_dim, dropout)


class RankSuitPair(nn.Module):
    """Wariant B w E3: osobne modele figury i koloru, wyjście jak w ``MultiHeadClassifier``."""

    def __init__(self, rank: CardNet, suit: CardNet):
        super().__init__()
        self.rank = rank
        self.suit = suit

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.rank(x), self.suit(x)


def card_log_probs(rank_logits: torch.Tensor, suit_logits: torch.Tensor) -> torch.Tensor:
    """Log-prawdopodobieństwa 52 kart ``[B, 52]`` z obu głów, przy niezależności figury i koloru.

    Kolejność kolumn jak w ``labels.py``: indeks karty = indeks koloru * 13 + indeks figury.
    """
    rank_lp = torch.log_softmax(rank_logits.float(), dim=1)
    suit_lp = torch.log_softmax(suit_logits.float(), dim=1)
    return (suit_lp[:, :, None] + rank_lp[:, None, :]).reshape(len(rank_lp), NUM_CLASSES)


def predict_cards(outputs) -> torch.Tensor:
    """Indeksy kart (0-51) z wyjścia modelu 52-klasowego albo pary logitów z dwóch głów."""
    if isinstance(outputs, tuple):
        outputs = card_log_probs(*outputs)
    return outputs.argmax(dim=1)


class RankSuitLoss(nn.Module):
    """Ważona suma entropii krzyżowych obu głów; cele to indeksy figury i koloru."""

    def __init__(self, rank_weight: float = 1.0, suit_weight: float = 1.0,
                 label_smoothing: float = 0.0):
        super().__init__()
        self.rank_weight = rank_weight
        self.suit_weight = suit_weight
        self.ce = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

    def components(self, outputs, targets) -> dict[str, torch.Tensor]:
        """Strata całkowita i składowe - składowe idą osobno do logu treningu."""
        (rank_logits, suit_logits), (rank_t, suit_t) = outputs, targets
        rank = self.ce(rank_logits, rank_t)
        suit = self.ce(suit_logits, suit_t)
        return {"loss": self.rank_weight * rank + self.suit_weight * suit,
                "loss_rank": rank, "loss_suit": suit}

    def forward(self, outputs, targets) -> torch.Tensor:
        return self.components(outputs, targets)["loss"]


PAIR_NAME = "rank_suit_pair"
MODELS = {"simple_cnn": SimpleCNN, "resnet18": resnet18, "mobilenet_v3_small": mobilenet_v3_small}


def build_model(cfg: dict[str, Any]) -> CardNet:
    """Model z sekcji ``model`` konfiguracji; ``name`` wybiera architekturę.

    ``multihead: true`` daje wariant z głowami figury i koloru na kręgosłupie tej architektury.
    """
    cfg = dict(cfg)
    name = cfg.pop("name", None)
    if name == PAIR_NAME:
        # wagi pary pochodzą z gotowych modeli, więc wagi z ImageNetu nie są potrzebne
        return RankSuitPair(*(
            build_model({k: False if k == "pretrained" else v for k, v in cfg[part].items()})
            for part in ("rank", "suit")))
    if name not in MODELS:
        raise ValueError(f"Nieznany model {name!r}; dostępne: {sorted(MODELS)}")
    freeze = cfg.pop("freeze_backbone", False)
    multihead = cfg.pop("multihead", False)
    if "channels" in cfg:
        cfg["channels"] = tuple(cfg["channels"])
    if multihead and "num_classes" in cfg:
        raise ValueError("multihead ma stałe głowy 13 + 4; num_classes nie dotyczy")

    model = MODELS[name](**cfg)
    if multihead:
        dropout = cfg.get("dropout", inspect.signature(MODELS[name]).parameters["dropout"].default)
        model = MultiHeadClassifier.from_model(model, dropout)
    if freeze:
        model.freeze_backbone(True)
    return model


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Liczba parametrów modelu - wartość do tabel w pracy, zamiast przybliżeń z planu."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
