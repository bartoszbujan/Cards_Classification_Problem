"""Kontur karty wewnątrz ramki detektora, który sam narożników nie podaje (plan, sekcja 7.1)."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from cardvision.detection import postprocess as pp
from cardvision.detection.base import Detection
from cardvision.detection.contour import ContourConfig, ContourDetector, FilterConfig


# pole konturu względem wycinka, a nie całego obrazu jak w detektorze. Gdy karta zlewa się
# z tłem, Otsu zaznacza cały wycinek; karta stojąca prosto zajmuje ok. 0,83 pola
CROP_AREA = {"min_area": 0.2, "max_area": 0.95}


@dataclass(frozen=True)
class SegmentConfig:
    margin: float = 0.05      # tło wokół ramki, potrzebne do progowania i pełnej krawędzi
    # kontur musi pokrywać się z ramką: przy kartach stykających się obejmuje też sąsiada,
    # a przy zasłoniętych tylko fragment karty
    min_iou: float = 0.8
    contour: ContourConfig = field(
        default_factory=lambda: ContourConfig(filters=FilterConfig(**CROP_AREA)))

    def __post_init__(self):
        if not 0 <= self.margin < 1:
            raise ValueError(f"margin musi być w [0, 1), jest {self.margin}")
        if not 0 <= self.min_iou <= 1:
            raise ValueError(f"min_iou musi być w [0, 1], jest {self.min_iou}")

    @classmethod
    def from_dict(cls, cfg: dict) -> SegmentConfig:
        cfg = dict(cfg)
        contour = dict(cfg.get("contour") or {})
        contour["filters"] = {**CROP_AREA, **(contour.get("filters") or {})}
        cfg["contour"] = ContourConfig.from_dict(contour)
        return cls(**cfg)


def add_contour(image: np.ndarray, detection: Detection,
                config: SegmentConfig | None = None) -> Detection:
    """Detekcja uzupełniona o kontur karty; bez zmian, gdy wiarygodnego konturu nie ma."""
    cfg = config or SegmentConfig()
    h, w = image.shape[:2]
    mx, my = detection.width * cfg.margin, detection.height * cfg.margin
    x0, y0, x1, y1 = detection.bbox
    x0, y0 = max(0, int(np.floor(x0 - mx))), max(0, int(np.floor(y0 - my)))
    x1, y1 = min(w, int(np.ceil(x1 + mx))), min(h, int(np.ceil(y1 + my)))
    if x1 <= x0 or y1 <= y0:
        return detection

    best, best_iou = None, cfg.min_iou
    for found in ContourDetector(cfg.contour).detect(image[y0:y1, x0:x1]):
        contour = found.contour + (x0, y0)
        box = (*contour.min(axis=0), *contour.max(axis=0))
        iou = pp.iou(box, detection.bbox)
        if iou >= best_iou:
            best, best_iou = contour, iou
    return detection if best is None else replace(detection, contour=best)
