"""Podstawowe przekształcenia obrazu i przeliczanie współrzędnych między skalami."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)   # RGB
IMAGENET_STD = (0.229, 0.224, 0.225)

RESIZE_MODES = ("letterbox", "resize")
NORMALIZATIONS = ("imagenet", "unit", "none")


@dataclass(frozen=True)
class Transform:
    """Odwzorowanie współrzędnych obrazu oryginalnego na przeskalowany.

    x' = x * scale_x + pad_x,  y' = y * scale_y + pad_y.
    Skale są liczone z rozmiaru po zaokrągleniu do pikseli, więc przy letterboxie mogą się
    nieznacznie różnić (a przy obrazach szerokości 1 px - wyraźnie); przeliczenie pozostaje
    dokładne. Przy zwykłej zmianie rozmiaru marginesów nie ma.
    """

    scale_x: float
    scale_y: float
    pad_x: float
    pad_y: float
    src_size: tuple[int, int]   # (szerokość, wysokość) oryginału
    dst_size: tuple[int, int]

    def forward(self, points) -> np.ndarray:
        """Punkty (N, 2) z oryginału do obrazu przeskalowanego."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        return pts * (self.scale_x, self.scale_y) + (self.pad_x, self.pad_y)

    def inverse(self, points) -> np.ndarray:
        """Punkty (N, 2) z obrazu przeskalowanego z powrotem do oryginału."""
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        return (pts - (self.pad_x, self.pad_y)) / (self.scale_x, self.scale_y)

    def boxes_inverse(self, boxes, clip: bool = True) -> np.ndarray:
        """Ramki (N, 4) w formacie xyxy z obrazu przeskalowanego do oryginału.

        Ramka sięgająca w margines letterboxu jest przycinana do granic oryginału.
        """
        b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        out = np.hstack([self.inverse(b[:, :2]), self.inverse(b[:, 2:])])
        if clip:
            w, h = self.src_size
            out[:, [0, 2]] = out[:, [0, 2]].clip(0, w)
            out[:, [1, 3]] = out[:, [1, 3]].clip(0, h)
        return out

    def boxes_forward(self, boxes) -> np.ndarray:
        """Ramki (N, 4) xyxy z oryginału do obrazu przeskalowanego."""
        b = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        return np.hstack([self.forward(b[:, :2]), self.forward(b[:, 2:])])


def _check_image(image: np.ndarray) -> None:
    if image.ndim not in (2, 3) or image.shape[0] == 0 or image.shape[1] == 0:
        raise ValueError(f"Nieprawidłowy obraz o kształcie {image.shape}")


def _interpolation(scale: float) -> int:
    # INTER_AREA przy zmniejszaniu ogranicza aliasing drobnych elementów indeksu
    return cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR


def resize(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, Transform]:
    """Zmiana rozmiaru do ``size`` = (szerokość, wysokość) bez zachowania proporcji."""
    _check_image(image)
    h, w = image.shape[:2]
    dst_w, dst_h = size
    sx, sy = dst_w / w, dst_h / h
    out = cv2.resize(image, (dst_w, dst_h), interpolation=_interpolation(min(sx, sy)))
    return out, Transform(sx, sy, 0.0, 0.0, (w, h), (dst_w, dst_h))


def letterbox(
    image: np.ndarray, size: tuple[int, int], pad_value: int = 114
) -> tuple[np.ndarray, Transform]:
    """Skalowanie z zachowaniem proporcji i dopełnienie do ``size`` = (szer., wys.).

    Obraz jest wyśrodkowany; marginesy mają stałą wartość ``pad_value``
    (114 jak w Ultralytics, żeby wejście detektora wyglądało tak samo jak przy treningu).
    """
    _check_image(image)
    h, w = image.shape[:2]
    dst_w, dst_h = size
    scale = min(dst_w / w, dst_h / h)
    # co najmniej 1 piksel - bardzo wąski obraz nie może zniknąć
    new_w = max(1, min(dst_w, round(w * scale)))
    new_h = max(1, min(dst_h, round(h * scale)))
    scaled = cv2.resize(image, (new_w, new_h), interpolation=_interpolation(scale))

    pad_x = (dst_w - new_w) // 2
    pad_y = (dst_h - new_h) // 2
    out = np.full((dst_h, dst_w) + image.shape[2:], pad_value, dtype=image.dtype)
    out[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = scaled
    # skale liczone z faktycznego rozmiaru po zaokrągleniu, żeby przeliczenie było dokładne
    return out, Transform(new_w / w, new_h / h, float(pad_x), float(pad_y), (w, h), (dst_w, dst_h))


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def normalize(image: np.ndarray, mode: str = "imagenet") -> np.ndarray:
    """uint8 RGB → float32: ``unit`` do [0, 1], ``imagenet`` dodatkowo statystykami ImageNetu."""
    if mode not in NORMALIZATIONS:
        raise ValueError(f"Nieznana normalizacja {mode!r}; dozwolone: {NORMALIZATIONS}")
    if mode == "none":
        return image
    out = image.astype(np.float32) / 255.0
    if mode == "imagenet":
        out = (out - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return out


@dataclass(frozen=True)
class PreprocessConfig:
    size: tuple[int, int] = (160, 224)   # (szerokość, wysokość), proporcja karty ~1:1,4
    mode: str = "letterbox"
    pad_value: int = 114
    to_rgb: bool = True
    normalization: str = "imagenet"

    def __post_init__(self):
        if self.mode not in RESIZE_MODES:
            raise ValueError(f"Nieznany tryb {self.mode!r}; dozwolone: {RESIZE_MODES}")
        if self.normalization not in NORMALIZATIONS:
            raise ValueError(
                f"Nieznana normalizacja {self.normalization!r}; dozwolone: {NORMALIZATIONS}"
            )
        if len(self.size) != 2 or min(self.size) < 1:
            raise ValueError(f"Nieprawidłowy rozmiar {self.size}")

    @classmethod
    def from_dict(cls, cfg: dict) -> PreprocessConfig:
        """Konfiguracja z sekcji ``preprocessing`` pliku YAML; rozmiar zapisany jako [szer., wys.]."""
        known = {"size", "mode", "pad_value", "to_rgb", "normalization"}
        unknown = set(cfg) - known
        if unknown:
            raise ValueError(f"Nieznane klucze preprocessingu: {sorted(unknown)}")
        kwargs = dict(cfg)
        if "size" in kwargs:
            kwargs["size"] = tuple(int(v) for v in kwargs["size"])
        return cls(**kwargs)


def preprocess(image: np.ndarray, cfg: PreprocessConfig) -> tuple[np.ndarray, Transform]:
    """Pełny preprocessing obrazu BGR według konfiguracji; zwraca też przekształcenie współrzędnych."""
    if cfg.mode == "letterbox":
        out, tf = letterbox(image, cfg.size, cfg.pad_value)
    else:
        out, tf = resize(image, cfg.size)
    if cfg.to_rgb and out.ndim == 3:
        out = bgr_to_rgb(out)
    return normalize(out, cfg.normalization), tf
