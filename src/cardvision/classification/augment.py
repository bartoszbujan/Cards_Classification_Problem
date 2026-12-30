"""Polityki augmentacji klasyfikatora budowane z plików YAML (sekcja 6 planu, E4).

Polityka to lista transformacji albumentations podanych nazwą klasy i parametrami
oraz własnych: ``Rotate180``, ``CornerSafeCutout`` i ``BoxCrop``. Odbicia lustrzane i zmiana
odcienia są odrzucane, o ile polityka jawnie na nie nie zezwala - jedno i drugie
niszczy cechy odróżniające karty (lustrzane cyfry, czerwony kontra czarny).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import albumentations as A
import cv2
import numpy as np
import yaml

from cardvision.classification.box_crop import BoxCrop

BORDER_MODES = {
    "constant": cv2.BORDER_CONSTANT,
    "replicate": cv2.BORDER_REPLICATE,
    "reflect": cv2.BORDER_REFLECT,
    "reflect_101": cv2.BORDER_REFLECT_101,
}

MIRROR_TRANSFORMS = {"HorizontalFlip", "VerticalFlip", "Transpose", "D4", "SquareSymmetry"}


class Rotate180(A.ImageOnlyTransform):
    """Obrót o 180° - karta leżąca na stole bywa odwrócona, a prostowanie tego nie rozróżnia."""

    def apply(self, img: np.ndarray, **params: Any) -> np.ndarray:
        return np.ascontiguousarray(img[::-1, ::-1])


class CornerSafeCutout(A.ImageOnlyTransform):
    """Wymazanie prostokątów poza narożnikami karty.

    Wymazany indeks narożny zostawiałby obraz bez informacji o karcie z zachowaną
    etykietą, dlatego prostokąt nie może zachodzić na żadną ze stref narożnych
    o wymiarach ``corner`` (ułamek szerokości, ułamek wysokości).
    """

    def __init__(
        self,
        num_holes: tuple[int, int] = (1, 3),
        hole_size: tuple[float, float] = (0.08, 0.18),
        corner: tuple[float, float] = (0.30, 0.25),
        max_tries: int = 20,
        p: float = 0.5,
    ):
        super().__init__(p=p)
        if not 1 <= num_holes[0] <= num_holes[1]:
            raise ValueError(f"Nieprawidłowa liczba prostokątów: {num_holes}")
        if not 0 < hole_size[0] <= hole_size[1] < 1:
            raise ValueError(f"Nieprawidłowy rozmiar prostokąta: {hole_size}")
        if not all(0 <= c < 0.5 for c in corner):
            raise ValueError(f"Strefa narożna musi być mniejsza niż pół boku: {corner}")
        self.num_holes = tuple(num_holes)
        self.hole_size = tuple(hole_size)
        self.corner = tuple(corner)
        self.max_tries = max_tries

    def _hits_corner(self, x0: int, y0: int, x1: int, y1: int, w: int, h: int) -> bool:
        cw, ch = self.corner[0] * w, self.corner[1] * h
        in_x = x0 < cw or x1 > w - cw
        in_y = y0 < ch or y1 > h - ch
        return in_x and in_y

    def get_params_dependent_on_data(self, params: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
        h, w = params["shape"][:2]
        rnd = self.py_random
        holes = []
        for _ in range(rnd.randint(*self.num_holes)):
            hw = max(1, round(w * rnd.uniform(*self.hole_size)))
            hh = max(1, round(h * rnd.uniform(*self.hole_size)))
            # losowanie z odrzucaniem; przy pechu prostokąt jest pomijany
            for _ in range(self.max_tries):
                x0, y0 = rnd.randint(0, w - hw), rnd.randint(0, h - hh)
                if not self._hits_corner(x0, y0, x0 + hw, y0 + hh, w, h):
                    color = tuple(rnd.randint(0, 255) for _ in range(3))
                    holes.append((x0, y0, x0 + hw, y0 + hh, color))
                    break
        return {"holes": holes}

    def apply(self, img: np.ndarray, holes=(), **params: Any) -> np.ndarray:
        if not holes:
            return img
        out = img.copy()
        for x0, y0, x1, y1, color in holes:
            out[y0:y1, x0:x1] = color[: out.shape[2]] if out.ndim == 3 else color[0]
        return out


CUSTOM_TRANSFORMS = {"Rotate180": Rotate180, "CornerSafeCutout": CornerSafeCutout, "BoxCrop": BoxCrop}


def _convert(params: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in params.items():
        if key == "border_mode" and isinstance(value, str):
            if value not in BORDER_MODES:
                raise ValueError(f"Nieznany border_mode {value!r}; dozwolone: {sorted(BORDER_MODES)}")
            value = BORDER_MODES[value]
        elif isinstance(value, list):
            value = tuple(value)   # YAML nie ma krotek, a albumentations oczekuje zakresów jako krotek
        out[key] = value
    return out


def _changes_hue(transform: A.BasicTransform) -> bool:
    # sprawdzana wartość po utworzeniu obiektu: HueSaturationValue ma domyślnie hue ±20,
    # więc pominięcie parametru w YAML też by go włączyło
    if isinstance(transform, A.HueSaturationValue):
        return any(v != 0 for v in transform.hue_shift_limit)
    if isinstance(transform, A.ColorJitter):
        return any(v != 0 for v in transform.hue)
    return False


def _make_transform(spec: dict[str, Any], allow_mirror: bool, allow_hue: bool) -> A.BasicTransform:
    spec = dict(spec)
    name = spec.pop("type", None)
    if name is None:
        raise ValueError(f"Transformacja bez pola 'type': {spec}")
    if name in MIRROR_TRANSFORMS and not allow_mirror:
        raise ValueError(f"{name} tworzy lustrzane indeksy; wymaga allow_mirror: true")

    cls = CUSTOM_TRANSFORMS.get(name) or getattr(A, name, None)
    if not (isinstance(cls, type) and issubclass(cls, A.BasicTransform)):
        raise ValueError(f"Nieznana transformacja {name!r}")
    transform = cls(**_convert(spec))
    if _changes_hue(transform) and not allow_hue:
        raise ValueError(f"{name} zmienia odcień (czerwony/czarny); wymaga allow_hue: true")
    return transform


class Augmentation:
    """Polityka augmentacji jako funkcja obraz RGB uint8 -> obraz RGB uint8."""

    def __init__(self, name: str, compose: A.Compose):
        self.name = name
        self.compose = compose

    def __call__(self, image: np.ndarray) -> np.ndarray:
        return self.compose(image=image)["image"]

    def set_seed(self, seed: int | None) -> None:
        """Albumentations ma własny generator, którego nie obejmuje ``set_seed`` z utils.

        Każdy worker DataLoadera dostaje kopię polityki z tym samym stanem, więc bez
        osobnego ziarna dla workera losowałyby identyczne augmentacje (F4-T7).
        """
        self.compose.set_random_seed(seed)

    def __repr__(self) -> str:
        return f"Augmentation({self.name!r}, {len(self.compose.transforms)} transformacji)"


def build_augmentation(cfg: dict[str, Any], seed: int | None = None) -> Augmentation:
    """Polityka z konfiguracji ``{name, allow_mirror, allow_hue, transforms: [...]}``."""
    known = {"name", "allow_mirror", "allow_hue", "transforms"}
    unknown = set(cfg) - known
    if unknown:
        raise ValueError(f"Nieznane klucze polityki augmentacji: {sorted(unknown)}")
    allow_mirror = bool(cfg.get("allow_mirror", False))
    allow_hue = bool(cfg.get("allow_hue", False))
    transforms = [_make_transform(s, allow_mirror, allow_hue) for s in cfg.get("transforms") or []]
    return Augmentation(cfg.get("name", "unnamed"), A.Compose(transforms, seed=seed))


def load_augmentation(path: str | Path, seed: int | None = None) -> Augmentation:
    """Polityka z pliku YAML w ``configs/augmentation/``."""
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("name", Path(path).stem)
    return build_augmentation(cfg, seed)
