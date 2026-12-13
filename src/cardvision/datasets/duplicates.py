"""Dwuetapowe wyszukiwanie kopii: kandydaci z pHash, rozstrzygnięcie porównaniem pikseli.

Wspólne dla audytu (F2-T4) i budowy podziałów (F2-T7), żeby oba skrypty łączyły
obrazy dokładnie tak samo.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cardvision.datasets.checks import ImageInfo
from cardvision.datasets.hashing import find_pairs, group_pairs
from cardvision.datasets.similarity import load_thumbnail, verify_pairs


def candidate_pairs(infos: list[ImageInfo], max_distance: int) -> dict[str, list[tuple[int, int, int]]]:
    """Kandydaci z pHash: oryginał-oryginał oraz oryginał-odbicie (bez par już znalezionych)."""
    valid = [i for i, info in enumerate(infos) if info.error is None]

    def remap(pairs):
        return [(valid[i], valid[j], d) for i, j, d in pairs]

    orig = [infos[i].hashes["orig"] for i in valid]
    flip = [infos[i].hashes["flip"] for i in valid]
    plain = remap(find_pairs(orig, max_distance=max_distance))
    known = {(i, j) for i, j, _ in plain}
    best: dict[tuple[int, int], int] = {}
    for i, j, d in remap(find_pairs(orig, flip, max_distance=max_distance)):
        key = (min(i, j), max(i, j))
        if key not in known:
            best[key] = min(d, best.get(key, d))
    return {"orig": plain, "flip": [(i, j, d) for (i, j), d in sorted(best.items())]}


def verify_candidates(root: Path, rel_paths: list[str], candidates, size: int,
                      percentile: float) -> dict[str, list[tuple[int, int, int, float]]]:
    """Odległość pikselowa dla każdej pary kandydatów: krotki (i, j, pHash, piksele)."""
    needed = sorted({k for pairs in candidates.values() for i, j, _ in pairs for k in (i, j)})
    print(f"Porównanie pikselowe: {sum(map(len, candidates.values()))} par, "
          f"{len(needed)} obrazów", flush=True)
    thumbs = {k: load_thumbnail(root / rel_paths[k], size) for k in needed}
    return {
        "orig": verify_pairs(candidates["orig"], thumbs, percentile),
        "flip": verify_pairs(candidates["flip"], thumbs, percentile, mirror=True),
    }


def rule_pairs(verified, label_of, max_pixel: float,
               max_phash: int) -> list[tuple[int, int, float]]:
    """Pary uznane za kopie regułą roboczą: ta sama etykieta i (piksele <= progu albo pHash <= progu).

    Odbicie lustrzane też jest kopią. Różna etykieta w ocenionej próbce (F2-T5) zawsze
    oznaczała różne karty, a sam próg pikselowy ich nie rozdzielał. Warunek pHash
    dodano w F2-T8 - łapie kopie przeskalowane i przycięte, dla których odległość
    pikselowa jest duża.
    """
    return [(i, j, pix) for pairs in verified.values() for i, j, hd, pix in pairs
            if label_of[i] == label_of[j] and (pix <= max_pixel or hd <= max_phash)]


def duplicate_groups(n: int, verified, label_of, max_pixel: float,
                     max_phash: int) -> np.ndarray:
    """Numer grupy kopii dla każdego z n obrazów (obraz bez kopii - grupa jednoelementowa)."""
    return group_pairs(n, rule_pairs(verified, label_of, max_pixel, max_phash))
