"""Losowanie układów kart do własnych zdjęć testowych (F7-T1)."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from cardvision.labels import CARDS

ARRANGEMENTS = ("straight", "rotated", "overlap", "fan")


@dataclass(frozen=True)
class Layout:
    layout_id: str
    arrangement: str
    cards: tuple[str, ...]


def _deal(deck: list[str], size: int, rng: random.Random) -> tuple[str, ...]:
    """Bierze karty z wierzchu talii; pustą talię uzupełnia, nie powtarzając kart w układzie."""
    if not 1 <= size <= len(CARDS):
        raise ValueError(f"Liczba kart w układzie poza zakresem 1-{len(CARDS)}: {size}")
    hand: list[str] = []
    while len(hand) < size:
        if not deck:
            deck.extend(c for c in CARDS if c not in hand)
            rng.shuffle(deck)
        hand.append(deck.pop())
    return tuple(hand)


def build_layouts(groups: Mapping[str, Sequence[Mapping]], seed: int) -> list[Layout]:
    """Losuje układy; każda grupa ma własną talię i własne ziarno."""
    layouts = []
    for prefix, parts in groups.items():
        # ziarno z nazwą grupy: zmiana jednej grupy nie przelosowuje pozostałych
        rng = random.Random(f"{seed}-{prefix}")
        deck: list[str] = []
        number = 0
        for part in parts:
            if part["arrangement"] not in ARRANGEMENTS:
                raise ValueError(f"Nieznany rodzaj układu: {part['arrangement']!r}")
            for size in part["sizes"]:
                number += 1
                layouts.append(Layout(f"{prefix}{number:02d}", part["arrangement"],
                                      _deal(deck, size, rng)))
    return layouts
