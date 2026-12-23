"""Ostrzeżenia zależne od położenia kart w kadrze i od oceny rozpoznania (plan, sekcja 9.6).

Ostrzeżenia o jakości wycinka powstają w ``preprocessing.quality``. Żadne ostrzeżenie nie
zmienia statusu karty - o nim decyduje tylko próg pewności.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

WARN_NO_CARDS = "nie wykryto kart"
WARN_EDGE = "karta poza kadrem"
WARN_OVERLAP = "karty nachodzą na siebie, możliwe zasłonięcie"
WARN_UNCERTAIN = "nie udało się jednoznacznie rozpoznać karty"


@dataclass(frozen=True)
class CheckConfig:
    edge_margin: float = 0.002    # odległość ramki od krawędzi, ułamek boku obrazu
    max_overlap: float = 0.03     # wspólne pole / pole mniejszej z dwóch kart

    def __post_init__(self):
        if not 0 <= self.edge_margin < 0.5:
            raise ValueError(f"edge_margin musi być w [0, 0.5), jest {self.edge_margin}")
        if not 0 <= self.max_overlap <= 1:
            raise ValueError(f"max_overlap musi być w [0, 1], jest {self.max_overlap}")


def touches_edge(bbox: Sequence[float], image_size: tuple[int, int], margin: float) -> bool:
    """Czy ramka dochodzi do krawędzi obrazu, czyli karta jest prawdopodobnie ucięta."""
    w, h = image_size
    x0, y0, x1, y1 = bbox
    return min(x0 / w, y0 / h, 1 - x1 / w, 1 - y1 / h) <= margin


def overlap_fractions(outlines: Sequence[np.ndarray | None]) -> list[float]:
    """Największe nakładanie każdej karty z inną, względem pola mniejszej z nich.

    Karta bez narożników (``None``) jest pomijana: ramki obróconych kart nachodzą na siebie
    także wtedy, gdy same karty leżą osobno.
    """
    hulls = [None if o is None else cv2.convexHull(np.asarray(o, np.float32)) for o in outlines]
    areas = [0.0 if hull is None else cv2.contourArea(hull) for hull in hulls]
    out = [0.0] * len(hulls)
    for i in range(len(hulls)):
        for j in range(i):
            smaller = min(areas[i], areas[j])
            if smaller <= 0:
                continue
            fraction = min(1.0, cv2.intersectConvexConvex(hulls[i], hulls[j])[0] / smaller)
            out[i], out[j] = max(out[i], fraction), max(out[j], fraction)
    return out


def layout_warnings(bboxes: Sequence[Sequence[float]], outlines: Sequence[np.ndarray | None],
                    image_size: tuple[int, int], config: CheckConfig) -> list[tuple[str, ...]]:
    """Ostrzeżenia o położeniu dla każdej karty. Nakładanie dostają obie karty z pary,
    bo z samych obrysów nie wiadomo, która leży na wierzchu."""
    result = []
    for bbox, overlap in zip(bboxes, overlap_fractions(outlines)):
        warnings = [WARN_EDGE] if touches_edge(bbox, image_size, config.edge_margin) else []
        if overlap > config.max_overlap:
            warnings.append(WARN_OVERLAP)
        result.append(tuple(warnings))
    return result
