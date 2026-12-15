"""Detektor konturowy - baseline z klasycznego CV (E7), bez uczenia."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml

from cardvision.detection import postprocess as pp
from cardvision.detection.base import CardDetector, Detection
from cardvision.preprocessing.basic import resize

THRESHOLD_METHODS = ("otsu", "adaptive")
POLARITIES = ("bright", "dark")


@dataclass(frozen=True)
class ThresholdConfig:
    method: str = "otsu"
    polarity: str = "bright"
    block_size: int = 51
    c: float = 10

    def __post_init__(self):
        if self.method not in THRESHOLD_METHODS:
            raise ValueError(f"Nieznana metoda progowania {self.method!r}; dozwolone: {THRESHOLD_METHODS}")
        if self.polarity not in POLARITIES:
            raise ValueError(f"Nieznana polaryzacja {self.polarity!r}; dozwolone: {POLARITIES}")
        if self.block_size < 3 or self.block_size % 2 == 0:
            raise ValueError(f"block_size musi być nieparzysty i >= 3, jest {self.block_size}")


@dataclass(frozen=True)
class FilterConfig:
    min_area: float = 0.005
    max_area: float = 0.90
    min_aspect: float = 1.15
    max_aspect: float = 2.20
    min_quad_fit: float = 0.85
    approx_eps: float = 0.02
    nms_iou: float = 0.5


@dataclass(frozen=True)
class ContourConfig:
    work_size: int = 1024
    blur: int = 5
    threshold: ThresholdConfig = field(default_factory=ThresholdConfig)
    morph_kernel: int = 5
    morph_iterations: int = 1
    filters: FilterConfig = field(default_factory=FilterConfig)

    def __post_init__(self):
        if self.blur and self.blur % 2 == 0:
            raise ValueError(f"blur musi być nieparzysty albo 0, jest {self.blur}")
        if self.work_size < 1:
            raise ValueError(f"work_size musi być dodatni, jest {self.work_size}")

    @classmethod
    def from_dict(cls, cfg: dict) -> ContourConfig:
        cfg = dict(cfg)
        cfg["threshold"] = ThresholdConfig(**cfg.get("threshold", {}))
        cfg["filters"] = FilterConfig(**cfg.get("filters", {}))
        return cls(**cfg)

    @classmethod
    def from_yaml(cls, path: str | Path) -> ContourConfig:
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})


class ContourDetector(CardDetector):
    name = "contour"

    def __init__(self, config: ContourConfig | None = None):
        self.config = config or ContourConfig()

    def binarize(self, image: np.ndarray) -> np.ndarray:
        """Maska kart (255) na obrazie roboczym - osobno, żeby dało się ją obejrzeć w F3-T10."""
        cfg = self.config
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if cfg.blur:
            gray = cv2.GaussianBlur(gray, (cfg.blur, cfg.blur), 0)

        t = cfg.threshold
        bright = t.polarity == "bright"
        if t.method == "otsu":
            flag = cv2.THRESH_BINARY if bright else cv2.THRESH_BINARY_INV
            _, mask = cv2.threshold(gray, 0, 255, flag | cv2.THRESH_OTSU)
        else:
            # próg "średnia + c" dla jasnych kart: zwykłe "średnia - c" zaznaczyłoby każdy
            # jednolity obszar, także tło; tu zostaje pas po jasnej stronie krawędzi karty
            flag = cv2.THRESH_BINARY if bright else cv2.THRESH_BINARY_INV
            c = -t.c if bright else t.c
            mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, flag, t.block_size, c)

        if cfg.morph_kernel:
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (cfg.morph_kernel, cfg.morph_kernel))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=cfg.morph_iterations)
        return mask

    def _detect(self, image: np.ndarray) -> list[Detection]:
        cfg = self.config
        h, w = image.shape[:2]
        scale = min(1.0, cfg.work_size / max(h, w))   # tylko zmniejszanie
        work, tf = resize(image, (max(1, round(w * scale)), max(1, round(h * scale))))

        contours, _ = cv2.findContours(self.binarize(work), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        f = cfg.filters
        dets = []
        for cnt in contours:
            if len(cnt) < 3:
                continue
            pts = tf.inverse(cnt.reshape(-1, 2).astype(np.float64))
            pts[:, 0] = pts[:, 0].clip(0, w)
            pts[:, 1] = pts[:, 1].clip(0, h)
            x0, y0 = pts.min(axis=0)
            x1, y1 = pts.max(axis=0)
            if x1 <= x0 or y1 <= y0:
                continue
            shape = pp.quad_shape(pts, f.approx_eps)
            if shape is None or shape.fit < f.min_quad_fit:
                continue
            if not f.min_aspect <= shape.aspect <= f.max_aspect:
                continue
            # pewność = dopasowanie do czworokąta; to inna wielkość niż pewność YOLO (E7)
            dets.append(Detection((x0, y0, x1, y1), shape.fit, contour=pts))

        dets = pp.filter_area(dets, float(h * w), f.min_area, f.max_area)
        return pp.nms(dets, f.nms_iou)
