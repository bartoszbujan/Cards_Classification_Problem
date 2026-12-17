"""Modele klasyfikatora kart (sekcja 8.2 planu)."""

from __future__ import annotations

import torch
from torch import nn

from cardvision.labels import NUM_CLASSES


def _conv_block(c_in: int, c_out: int) -> list[nn.Module]:
    # bez biasu - BatchNorm i tak dodaje przesunięcie
    return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True)]


class SimpleCNN(nn.Module):
    """Własna sieć bazowa do E1 i E2: cztery bloki Conv-BN-ReLU, global average pooling.

    Pierwsze trzy bloki kończą się MaxPool(2), ostatni uśrednianiem po całej mapie,
    więc sieć działa dla dowolnej rozdzielczości wejścia (E8). ``features`` zwraca
    wektor cech, z którego korzysta też wariant z dwiema głowami (F4-T6).
    """

    def __init__(self, num_classes: int = NUM_CLASSES,
                 channels: tuple[int, ...] = (32, 64, 128, 256), dropout: float = 0.4):
        super().__init__()
        if len(channels) < 1:
            raise ValueError("SimpleCNN potrzebuje co najmniej jednego bloku")
        layers: list[nn.Module] = []
        c_in = 3
        for i, c_out in enumerate(channels):
            layers += _conv_block(c_in, c_out)
            layers.append(nn.MaxPool2d(2) if i < len(channels) - 1 else nn.AdaptiveAvgPool2d(1))
            c_in = c_out
        self.features = nn.Sequential(*layers, nn.Flatten())
        self.feature_dim = c_in
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(c_in, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    """Liczba parametrów modelu - wartość do tabel w pracy, zamiast przybliżeń z planu."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
