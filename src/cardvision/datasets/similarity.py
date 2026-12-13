"""Potwierdzanie kandydatów na duplikaty porównaniem pikselowym (F2-T4).

pHash 8x8 w skali szarości nie odróżnia różnych kart z tej samej talii (np. 3♠ i 3♣
na tym samym tle), bo pomija kolor i kształt drobnych symboli. Dlatego służy tylko do
wyboru kandydatów, a o duplikacie decyduje porównanie obrazów w kolorze i wyższej
rozdzielczości.

Miarą jest wysoki percentyl różnicy pikseli, a nie średnia: różnica między dwiema
kartami jednej talii jest mała powierzchniowo, ale silna lokalnie, więc średnia
by ją rozmyła.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_thumbnail(path: Path, size: int) -> np.ndarray:
    """Obraz RGB przeskalowany do size x size, uint8."""
    with Image.open(path) as img:
        img = img.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


def pixel_distance(a: np.ndarray, b: np.ndarray, percentile: float = 99.0) -> float:
    """Percentyl największej różnicy kanałów w każdym pikselu, w skali 0-255."""
    if a.shape != b.shape:
        raise ValueError(f"Różne rozmiary obrazów: {a.shape} i {b.shape}")
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).max(axis=2)
    return float(np.percentile(diff, percentile))


def verify_pairs(
    pairs,
    thumbnails: dict[int, np.ndarray],
    percentile: float = 99.0,
    mirror: bool = False,
) -> list[tuple[int, int, int, float]]:
    """Dla par (i, j, odległość pHash) dolicza odległość pikselową.

    ``mirror=True`` porównuje obraz i z lustrzanym odbiciem obrazu j - do sprawdzania
    kandydatów znalezionych przez wariant odbity.
    """
    result = []
    for i, j, hash_distance in pairs:
        b = thumbnails[j][:, ::-1] if mirror else thumbnails[j]
        result.append((i, j, hash_distance, pixel_distance(thumbnails[i], b, percentile)))
    return result
