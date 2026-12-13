"""Hash percepcyjny i wyszukiwanie prawie identycznych obrazów (sekcja 5.3 planu).

Używane w audycie (F2-T4), przy budowie podziałów (F2-T7) i w dowodzie braku
przecieku (F2-T8), dlatego progi nie są tu zaszyte - podaje je wywołujący.
"""

from __future__ import annotations

import imagehash
import numpy as np
from PIL import Image

# Warianty hasha: oryginał i odbicie lustrzane (kopia po augmentacji odbiciem).
# Obrotu o 180° nie ma - większość kart jest symetryczna względem takiego obrotu,
# więc jego hash prawie nie różni się od hasha oryginału (F2-T4).
VARIANTS = ("orig", "flip")


def phash(image: Image.Image, hash_size: int = 8) -> int:
    """pHash obrazu jako liczba całkowita (hash_size**2 bitów)."""
    bits = imagehash.phash(image, hash_size=hash_size).hash.flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def phash_variants(image: Image.Image, hash_size: int = 8) -> dict[str, int]:
    """pHash oryginału i obrazu odbitego w poziomie."""
    return {
        "orig": phash(image, hash_size),
        "flip": phash(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), hash_size),
    }


def _as_uint64(hashes) -> np.ndarray:
    arr = np.asarray(hashes, dtype=np.uint64)
    if arr.ndim != 1:
        raise ValueError("Oczekiwano jednowymiarowej listy hashy")
    return arr


def find_pairs(
    hashes_a,
    hashes_b=None,
    max_distance: int = 10,
    chunk: int = 1024,
) -> list[tuple[int, int, int]]:
    """Pary (i, j, odległość Hamminga) o odległości <= max_distance.

    Bez ``hashes_b`` porównuje listę samą ze sobą i zwraca tylko pary i < j.
    Z ``hashes_b`` porównuje każdy element a z każdym b, pomijając i == j - to
    przypadek wariantów tego samego zbioru (np. oryginały kontra obrócone), gdzie
    para obrazu z samym sobą nic nie znaczy.

    Działa tylko dla hashy do 64 bitów (hash_size <= 8).
    """
    a = _as_uint64(hashes_a)
    same = hashes_b is None
    b = a if same else _as_uint64(hashes_b)
    if not same and len(a) != len(b):
        raise ValueError("Listy wariantów muszą mieć tę samą długość")

    pairs: list[tuple[int, int, int]] = []
    for start in range(0, len(a), chunk):
        block = a[start:start + chunk]
        dist = np.bitwise_count(block[:, None] ^ b[None, :])
        rows, cols = np.nonzero(dist <= max_distance)
        rows_global = rows + start
        if same:
            keep = cols > rows_global
        else:
            keep = cols != rows_global
        for i, j, d in zip(rows_global[keep], cols[keep], dist[rows[keep], cols[keep]]):
            pairs.append((int(i), int(j), int(d)))
    return pairs


def group_pairs(n: int, pairs) -> np.ndarray:
    """Identyfikatory grup (spójnych składowych) dla n elementów połączonych parami.

    Element bez żadnej pary tworzy grupę jednoelementową. Numery grup są kolejne
    i nadawane w kolejności pierwszego wystąpienia, więc wynik jest powtarzalny.
    """
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pair in pairs:
        ra, rb = find(pair[0]), find(pair[1])
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    roots: dict[int, int] = {}
    groups = np.empty(n, dtype=np.int64)
    for i in range(n):
        groups[i] = roots.setdefault(find(i), len(roots))
    return groups
