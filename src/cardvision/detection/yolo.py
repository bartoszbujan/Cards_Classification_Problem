"""Detektor YOLO za wspólnym interfejsem CardDetector (F5-T6)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from cardvision.detection import postprocess as pp
from cardvision.detection.base import CardDetector, Detection
from cardvision.utils.experiment import REPO_ROOT


@dataclass(frozen=True)
class YoloFilterConfig:
    min_area: float = 0.002
    max_area: float = 1.0
    nms_iou: float = 0.75


@dataclass(frozen=True)
class YoloConfig:
    weights: str
    imgsz: int = 640
    conf: float = 0.25
    max_det: int = 100
    device: str | None = None
    filters: YoloFilterConfig = field(default_factory=YoloFilterConfig)

    def __post_init__(self):
        if not 0.0 <= self.conf <= 1.0:
            raise ValueError(f"conf poza [0, 1]: {self.conf}")
        if self.imgsz < 32:
            raise ValueError(f"imgsz musi być >= 32, jest {self.imgsz}")

    @classmethod
    def from_dict(cls, cfg: dict) -> YoloConfig:
        cfg = dict(cfg)
        cfg["filters"] = YoloFilterConfig(**cfg.get("filters", {}))
        return cls(**cfg)

    @classmethod
    def from_yaml(cls, path: str | Path) -> YoloConfig:
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})

    @property
    def weights_path(self) -> Path:
        p = Path(self.weights)
        return p if p.is_absolute() else REPO_ROOT / p


def to_detections(boxes: np.ndarray, scores: np.ndarray, width: int, height: int) -> list[Detection]:
    """Ramki xyxy w pikselach obrazu -> Detection; przycięte do obrazu, puste pominięte."""
    dets = []
    for (x0, y0, x1, y1), score in zip(boxes, scores):
        x0, x1 = np.clip((x0, x1), 0, width)
        y0, y1 = np.clip((y0, y1), 0, height)
        if x1 > x0 and y1 > y0:
            dets.append(Detection((x0, y0, x1, y1), float(score)))
    return dets


class YoloDetector(CardDetector):
    """Zwraca same ramki: narożniki karty trzeba wyznaczyć osobno na wycinku."""

    name = "yolo"

    def __init__(self, config: YoloConfig):
        # bez tej kontroli Ultralytics próbuje pobrać brakujący plik z sieci
        if not config.weights_path.is_file():
            raise FileNotFoundError(f"Brak wag detektora: {config.weights_path}. "
                                    "Pobranie: python scripts/download_models.py")
        from ultralytics import YOLO

        self.config = config
        self.model = YOLO(str(config.weights_path))

    def _detect(self, image: np.ndarray) -> list[Detection]:
        cfg = self.config
        h, w = image.shape[:2]
        # Ultralytics przyjmuje tablice BGR i sam przelicza ramki z letterboxa na obraz wejściowy
        result = self.model.predict(image, imgsz=cfg.imgsz, conf=cfg.conf, max_det=cfg.max_det,
                                    device=cfg.device, verbose=False)[0]
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()

        f = cfg.filters
        dets = to_detections(boxes, scores, w, h)
        dets = pp.filter_area(dets, float(h * w), f.min_area, f.max_area)
        return pp.nms(dets, f.nms_iou)
