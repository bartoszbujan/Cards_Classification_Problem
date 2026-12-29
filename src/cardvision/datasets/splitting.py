"""Podział na train / val / test na poziomie grup obrazów (F2-T7, sekcja 5.5 planu).

Jednostką podziału jest grupa: kopie jednego obrazu (zbiór klasyfikacyjny) albo seria
zdjęć (zbiór detekcyjny). Cała grupa trafia do jednego podziału, więc kopia obrazu
treningowego nie może pojawić się w teście.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict

SPLIT_NAMES = ("train", "val", "test")


def assign_groups(sizes: dict[int, int], ratios: dict[str, float],
                  rng: random.Random) -> dict[int, str]:
    """Przydział grup do podziałów tak, by liczba obrazów była bliska udziałom ``ratios``.

    Grupy idą w losowej kolejności, a każda trafia do podziału, któremu najwięcej brakuje
    do celu. Kolejność od największych grup trzymałaby się udziałów dokładniej, ale
    wszystkie grupy wieloobrazowe lądowały wtedy w train (F2-T7).
    """
    order = list(sizes)
    rng.shuffle(order)
    total = sum(sizes.values())
    names = list(ratios)
    filled = dict.fromkeys(names, 0)
    result = {}
    for g in order:
        target = max(names, key=lambda s: (ratios[s] * total - filled[s], -names.index(s)))
        result[g] = target
        filled[target] += sizes[g]
    return result


def stratified_group_split(groups: list[int], labels: list[str], ratios: dict[str, float],
                           seed: int) -> list[str]:
    """Podział obrazów osobno w każdej klasie, z grupami jako niepodzielnymi jednostkami.

    Wymaga, by grupa miała jedną etykietę - reguła grupowania z F2-T5 łączy tylko obrazy
    o tej samej etykiecie, więc jest to spełnione z założenia.
    """
    label_of_group: dict[int, str] = {}
    for g, lab in zip(groups, labels):
        if label_of_group.setdefault(g, lab) != lab:
            raise ValueError(f"Grupa {g} ma różne etykiety: {label_of_group[g]}, {lab}")
    sizes = Counter(groups)
    by_label: dict[str, dict[int, int]] = defaultdict(dict)
    for g, lab in label_of_group.items():
        by_label[lab][g] = sizes[g]

    rng = random.Random(seed)
    split_of_group: dict[int, str] = {}
    for lab in sorted(by_label):
        split_of_group |= assign_groups(by_label[lab], ratios, rng)
    return [split_of_group[g] for g in groups]


def train_subset(entries: list[dict], fraction: float, seed: int) -> list[dict]:
    """Część wpisów zbioru treningowego z zachowanym rozkładem klas i całymi grupami kopii (E2)."""
    if not 0 < fraction < 1:
        raise ValueError(f"Udział podzbioru musi leżeć między 0 a 1, podano {fraction}")
    part = stratified_group_split([e["group"] for e in entries], [e["label"] for e in entries],
                                  {"subset": fraction, "rest": 1 - fraction}, seed)
    return [e for e, p in zip(entries, part) if p == "subset"]


def covers_all(split_of: list[str], classes_of: list[set[str]], required: set[str]) -> dict:
    """Klasy z ``required`` brakujące w każdym podziale (pusty słownik = pełne pokrycie)."""
    present: dict[str, set[str]] = defaultdict(set)
    for s, classes in zip(split_of, classes_of):
        present[s] |= classes
    names = sorted(set(split_of))
    return {s: sorted(required - present[s]) for s in names if required - present[s]}


def search_group_split(groups: list[int], classes_of: list[set[str]], required: set[str],
                       ratios: dict[str, float], seed: int, max_attempts: int,
                       tolerance: float) -> tuple[list[str], int]:
    """Losowe przydziały grup aż do pierwszego, w którym każdy podział ma wszystkie klasy.

    Dla zbioru detekcyjnego - grupy (serie) są duże i nieliczne, a obraz ma kilka klas,
    więc stratyfikacja po klasie nie jest możliwa. Przydział jest też odrzucany, gdy udział
    któregoś podziału odbiega od celu o więcej niż ``tolerance``. Zwraca podział i numer
    próby (od 0), żeby wynik dało się odtworzyć.
    """
    sizes = Counter(groups)
    total = len(groups)
    rng = random.Random(seed)
    for attempt in range(max_attempts):
        split_of_group = assign_groups(sizes, ratios, rng)
        split_of = [split_of_group[g] for g in groups]
        counts = Counter(split_of)
        if any(abs(counts[s] / total - r) > tolerance for s, r in ratios.items()):
            continue
        if not covers_all(split_of, classes_of, required) and set(counts) == set(ratios):
            return split_of, attempt
    raise RuntimeError(f"Brak podziału z pełnym pokryciem klas w {max_attempts} próbach")
