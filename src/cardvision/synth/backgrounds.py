"""Tła scen syntetycznych: własne zdjęcia powierzchni i tła proceduralne (F5-T2).

Zdjęcia powierzchni (stół, obrus, blat) leżą w ``data/own/backgrounds/``. Tła proceduralne
uzupełniają je o kolory i faktury, których nie ma na zdjęciach, i pozwalają uruchomić
generator, zanim zdjęcia powstaną.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from cardvision.synth.distractors import pattern_image

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
PROCEDURAL_KINDS = ("flat", "gradient", "blotches")


def list_background_files(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(p for p in directory.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)


def _random_color(rng: np.random.Generator) -> np.ndarray:
    # HSV z ograniczonym nasyceniem - jaskrawe tła są na stołach rzadkie
    hsv = np.array([[[rng.integers(0, 180), rng.integers(0, 200), rng.integers(30, 240)]]], np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)


def procedural_background(rng: np.random.Generator, size: int, kind: str | None = None) -> tuple[np.ndarray, str]:
    """Kwadratowe tło BGR uint8 i nazwa jego rodzaju."""
    kind = kind or str(rng.choice(PROCEDURAL_KINDS))
    c1, c2 = _random_color(rng), _random_color(rng)
    if kind == "flat":
        img = np.broadcast_to(c1, (size, size, 3)).astype(np.float32)
    elif kind == "gradient":
        angle = rng.uniform(0, 2 * np.pi)
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
        t = (np.cos(angle) * xx + np.sin(angle) * yy)
        t = (t - t.min()) / max(float(t.max() - t.min()), 1e-6)
        img = c1 + t[..., None] * (c2 - c1)
    elif kind == "blotches":
        # szum niskich częstotliwości: mała losowa siatka powiększona interpolacją
        cells = int(rng.integers(3, 12))
        t = cv2.resize(rng.random((cells, cells), dtype=np.float32), (size, size),
                       interpolation=cv2.INTER_CUBIC).clip(0, 1)
        img = c1 + t[..., None] * (c2 - c1)
    else:
        raise ValueError(f"Nieznany rodzaj tła: {kind}")
    img = img + rng.normal(0, rng.uniform(0, 8), (size, size, 1)).astype(np.float32)
    return img.clip(0, 255).astype(np.uint8), kind


def photo_background(image: np.ndarray, rng: np.random.Generator, size: int, extent: float = 1.0,
                     scale_range: tuple[float, float] = (0.5, 1.0)) -> np.ndarray:
    """Losowy kwadratowy fragment zdjęcia jako tło o boku ``size * extent``.

    Skala faktury jest losowana względem ``size``, więc większe ``extent`` daje większy
    obszar stołu, a nie powiększoną fakturę. Gdy zdjęcie jest za małe, fragment obejmuje
    całe zdjęcie i faktura jest wtedy drobniejsza.
    """
    h, w = image.shape[:2]
    out = max(1, round(size * extent))
    side = min(min(h, w), int(min(h, w) * rng.uniform(*scale_range) * extent))
    side = max(side, 1)
    y0 = int(rng.integers(0, h - side + 1))
    x0 = int(rng.integers(0, w - side + 1))
    crop = image[y0:y0 + side, x0:x0 + side]
    if rng.random() < 0.5:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    interp = cv2.INTER_AREA if side > out else cv2.INTER_LINEAR
    return cv2.resize(crop, (out, out), interpolation=interp)


class BackgroundPool:
    """Zdjęcia teł trzymane w pamięci po zmniejszeniu, żeby nie dekodować ich przy każdej scenie."""

    def __init__(self, files: list[Path], size: int, procedural_prob: float, pattern_prob: float = 0.0):
        for name, p in (("procedural_prob", procedural_prob), ("pattern_prob", pattern_prob)):
            if not 0 <= p <= 1:
                raise ValueError(f"{name} poza [0, 1]: {p}")
        self.pattern_prob = pattern_prob
        self.size = size
        self.procedural_prob = procedural_prob if files else 1.0
        self.files = files
        self._images: list[np.ndarray] = []
        for path in files:
            img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                raise OSError(f"Nie udało się wczytać tła {path}")
            # zapas 2x na losowanie fragmentu i skali
            limit = 2 * size
            k = limit / min(img.shape[:2])
            if k < 1:
                img = cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
            self._images.append(img)

    def sample(self, rng: np.random.Generator, extent: float = 1.0) -> tuple[np.ndarray, str]:
        """Tło o boku ``size * extent`` i jego opis (nazwa pliku albo ``procedural:<rodzaj>``)."""
        # bez losowania przy 0, żeby sceny v2 dało się odtworzyć z tych samych ziaren
        if self.pattern_prob > 0 and rng.random() < self.pattern_prob:
            side = max(1, round(self.size * extent))
            return pattern_image(rng, side, side, rng.uniform(0.06, 0.25) * self.size), "procedural:pattern"
        if rng.random() < self.procedural_prob:
            img, kind = procedural_background(rng, max(1, round(self.size * extent)))
            return img, f"procedural:{kind}"
        i = int(rng.integers(len(self._images)))
        return photo_background(self._images[i], rng, self.size, extent), self.files[i].name

    def random_patch(self, rng: np.random.Generator, aspect: float) -> np.ndarray | None:
        """Pionowy wycinek zdjęcia tła o proporcji ``aspect``; None, gdy nie ma zdjęć."""
        if not self._images:
            return None
        image = self._images[int(rng.integers(len(self._images)))]
        h, w = image.shape[:2]
        ph = max(2, int(min(h, w) * rng.uniform(0.3, 0.9)))
        pw = max(2, round(ph / aspect))
        y0, x0 = int(rng.integers(0, h - ph + 1)), int(rng.integers(0, w - pw + 1))
        return image[y0:y0 + ph, x0:x0 + pw]
