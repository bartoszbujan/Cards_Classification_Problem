"""Typy wyników pipeline'u - wspólne dla CLI, GUI i ewaluacji."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from cardvision.labels import card_to_index


class CardStatus(StrEnum):
    """Ocena wiarygodności rozpoznania; ``NOT_ASSESSED``, gdy konfiguracja nie ma progu."""

    NOT_ASSESSED = "nieoceniona"
    CERTAIN = "pewna"
    UNCERTAIN = "niepewna"


def _check_probability(value, name: str) -> float:
    if not 0.0 <= value <= 1.0:     # odrzuca też NaN
        raise ValueError(f"{name} poza [0, 1]: {value}")
    return float(value)


@dataclass(frozen=True, eq=False)
class CardResult:
    """Jedna rozpoznana karta, współrzędne w pikselach obrazu oryginalnego.

    top_k:      pary (kod karty, prawdopodobieństwo), malejąco; pierwsza to najlepsza hipoteza
    score:      wartość porównana z progiem pewności (np. margines), jeśli był
    rectified:  False, gdy wycinek powstał bez korekcji perspektywy
    corners:    (4, 2) - narożniki użyte do prostowania, jeśli były
    warnings:   uwagi o rozpoznaniu, położeniu karty i jakości wycinka
    """

    bbox: tuple[float, float, float, float]
    det_confidence: float
    top_k: tuple[tuple[str, float], ...]
    rectified: bool
    corners: np.ndarray | None = None
    status: CardStatus = CardStatus.NOT_ASSESSED
    score: float | None = None
    warnings: tuple[str, ...] = ()

    def __post_init__(self):
        bbox = tuple(float(v) for v in self.bbox)
        if len(bbox) != 4 or not all(math.isfinite(v) for v in bbox):
            raise ValueError(f"bbox musi mieć 4 skończone wartości, podano {self.bbox}")
        if not (bbox[0] < bbox[2] and bbox[1] < bbox[3]):
            raise ValueError(f"Pusta lub odwrócona ramka: {self.bbox}")
        object.__setattr__(self, "bbox", bbox)
        object.__setattr__(self, "det_confidence",
                           _check_probability(self.det_confidence, "det_confidence"))

        if not self.top_k:
            raise ValueError("top_k nie może być puste")
        top_k = []
        for card, prob in self.top_k:
            card_to_index(card)  # walidacja kodu
            top_k.append((card, _check_probability(prob, "prawdopodobieństwo")))
        if any(a[1] < b[1] for a, b in zip(top_k, top_k[1:])):
            raise ValueError(f"top_k musi być posortowane malejąco: {top_k}")
        object.__setattr__(self, "top_k", tuple(top_k))

        if self.corners is not None:
            corners = np.asarray(self.corners, dtype=np.float64)
            if corners.shape != (4, 2) or not np.isfinite(corners).all():
                raise ValueError("corners musi mieć kształt (4, 2) i skończone wartości")
            object.__setattr__(self, "corners", corners)
        object.__setattr__(self, "rectified", bool(self.rectified))
        object.__setattr__(self, "status", CardStatus(self.status))
        if self.score is not None:
            object.__setattr__(self, "score", _check_probability(self.score, "score"))
        object.__setattr__(self, "warnings", tuple(self.warnings))

    @property
    def card(self) -> str:
        """Najlepsza hipoteza, także niepewna; do raportowania służy ``recognized``."""
        return self.top_k[0][0]

    @property
    def recognized(self) -> str | None:
        """Rozpoznana karta albo ``None``, gdy pewność jest poniżej progu."""
        return None if self.status is CardStatus.UNCERTAIN else self.card

    @property
    def hypotheses(self) -> tuple[tuple[str, float], ...]:
        """Dwie najlepsze hipotezy niepewnej karty; dla pozostałych puste."""
        return self.top_k[:2] if self.status is CardStatus.UNCERTAIN else ()

    @property
    def confidence(self) -> float:
        return self.top_k[0][1]

    def to_dict(self) -> dict:
        return {
            "card": self.recognized,
            "confidence": self.confidence,
            "status": self.status.value,
            "score": self.score,
            "top_k": [{"card": card, "confidence": prob} for card, prob in self.top_k],
            "bbox": list(self.bbox),
            "det_confidence": self.det_confidence,
            "rectified": self.rectified,
            "corners": None if self.corners is None else self.corners.tolist(),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True, eq=False)
class FrameResult:
    """Wynik dla jednego obrazu; brak kart to pusta krotka ``cards``.

    image_size:  (szerokość, wysokość) obrazu oryginalnego
    times_ms:    czasy etapów ze ``StageTimer``
    warnings:    uwagi do całego obrazu; dotyczące jednej karty są w ``CardResult.warnings``
    """

    image_size: tuple[int, int]
    cards: tuple[CardResult, ...] = ()
    times_ms: dict[str, float] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    source: str | None = None

    def __post_init__(self):
        size = tuple(int(v) for v in self.image_size)
        if len(size) != 2 or min(size) < 1:
            raise ValueError(f"Nieprawidłowy rozmiar obrazu: {self.image_size}")
        times = {str(name): float(ms) for name, ms in self.times_ms.items()}
        if not all(math.isfinite(ms) and ms >= 0 for ms in times.values()):
            raise ValueError(f"Nieprawidłowe czasy etapów: {self.times_ms}")
        object.__setattr__(self, "image_size", size)
        object.__setattr__(self, "cards", tuple(self.cards))
        object.__setattr__(self, "times_ms", times)
        object.__setattr__(self, "warnings", tuple(self.warnings))
        if self.source is not None:
            object.__setattr__(self, "source", str(self.source))

    @property
    def total_ms(self) -> float:
        return sum(self.times_ms.values())

    def to_dict(self) -> dict:
        return {
            "source": self.source,
            "image_size": list(self.image_size),
            "cards": [card.to_dict() for card in self.cards],
            "times_ms": dict(self.times_ms),
            "total_ms": self.total_ms,
            "warnings": list(self.warnings),
        }

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent, allow_nan=False)
