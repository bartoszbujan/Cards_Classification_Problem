"""Wspólny interfejs detektorów kart - konturowy i YOLO podłączane są tak samo."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class Detection:
    """Jedna wykryta karta, we współrzędnych obrazu oryginalnego (piksele).

    bbox:            (x0, y0, x1, y1), x0 < x1, y0 < y1
    det_confidence:  pewność detekcji w [0, 1]; detektor konturowy, który nie ma
                     naturalnej miary pewności, podaje własną ocenę dopasowania
    corners:         (4, 2) float - narożniki karty, jeśli detektor je wyznacza
                     (konturowy i YOLO z narożnikami); kolejność ustala dopiero geometry.corners
    contour:         (N, 2) - kontur źródłowy, do wizualizacji i diagnostyki
    """

    bbox: tuple[float, float, float, float]
    det_confidence: float
    corners: np.ndarray | None = None
    contour: np.ndarray | None = None

    def __post_init__(self):
        if len(self.bbox) != 4:
            raise ValueError(f"bbox musi mieć 4 wartości, podano {self.bbox}")
        x0, y0, x1, y1 = (float(v) for v in self.bbox)
        if not (x0 < x1 and y0 < y1):
            raise ValueError(f"Pusta lub odwrócona ramka: {self.bbox}")
        object.__setattr__(self, "bbox", (x0, y0, x1, y1))

        if not 0.0 <= self.det_confidence <= 1.0:
            raise ValueError(f"det_confidence poza [0, 1]: {self.det_confidence}")
        object.__setattr__(self, "det_confidence", float(self.det_confidence))

        if self.corners is not None:
            corners = np.asarray(self.corners, dtype=np.float64)
            if corners.shape != (4, 2):
                raise ValueError(f"corners musi mieć kształt (4, 2), jest {corners.shape}")
            object.__setattr__(self, "corners", corners)
        if self.contour is not None:
            contour = np.asarray(self.contour).reshape(-1, 2)
            object.__setattr__(self, "contour", contour)

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> float:
        return self.width * self.height


class CardDetector(ABC):
    """Detektor kart niezależny od klasy karty.

    Wejście: obraz BGR uint8 (H, W, 3) w oryginalnej rozdzielczości.
    Wyjście: lista ``Detection`` posortowana malejąco po ``det_confidence``,
    współrzędne w pikselach tego samego obrazu. Detektor, który wewnętrznie skaluje
    obraz (np. letterbox), sam przelicza wyniki z powrotem.
    Brak kart to pusta lista, a nie wyjątek.
    """

    name: str = "base"

    @abstractmethod
    def _detect(self, image: np.ndarray) -> list[Detection]:
        """Właściwa detekcja; kolejność wyników dowolna."""

    def detect(self, image: np.ndarray) -> list[Detection]:
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError(
                f"Oczekiwano obrazu BGR uint8 (H, W, 3), jest {image.shape} {image.dtype}"
            )
        detections = self._detect(image)
        return sorted(detections, key=lambda d: d.det_confidence, reverse=True)
