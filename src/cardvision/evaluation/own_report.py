"""Wyniki na własnych zdjęciach w rozbiciu na sesje (F7-T10)."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

ALL = "razem"


def wilson_interval(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% przedział ufności odsetka; w odróżnieniu od przybliżenia normalnego działa też przy 0 i 100%."""
    if n <= 0 or not 0 <= correct <= n:
        raise ValueError(f"Niepoprawne liczności: {correct}/{n}")
    p = correct / n
    center, scale = p + z * z / (2 * n), 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (center - half) / scale), min(1.0, (center + half) / scale))


def format_share(correct: int, n: int) -> str:
    low, high = wilson_interval(correct, n)
    return f"{correct}/{n} ({correct / n:.1%}; {low:.1%}-{high:.1%})"


def classifier_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Predykcje z ``evaluate.py`` policzone według sesji (pierwszy człon ścieżki wycinka)."""
    session = predictions["file"].str.split("/").str[0]
    correct = predictions["true"] == predictions["pred"]
    table = pd.DataFrame({"n": correct.groupby(session).size(),
                          "correct": correct.groupby(session).sum()})
    table.loc[ALL] = table.sum()
    return table


def pipeline_table(cards: pd.DataFrame, crops: pd.DataFrame) -> pd.DataFrame:
    """Wynik potoku (``cards.csv``) według sesji, osobno karty całe i zasłonięte.

    Fałszywe detekcje nie należą do żadnej karty, więc są liczone tylko przy całych.
    """
    cards = cards.assign(photo=[Path(f).name for f in cards["file"]])
    cards["session"] = cards["photo"].str.split("_").str[0]
    known = cards[cards["true"].notna()].merge(
        crops.rename(columns={"card": "true"})[["photo", "true", "visible"]],
        on=["photo", "true"], how="left", validate="one_to_one")
    if known["visible"].isna().any():
        raise ValueError("Karty z wyników nie ma na liście wycinków")
    known["covered"] = known["visible"] < 1
    known["found"] = known["pred"].notna()
    known["correct"] = known["true"] == known["pred"]
    known["rectified"] = known["rectified"].eq(True)
    known["n"] = 1
    sums = ["n", "found", "correct", "rectified"]
    table = known.groupby(["covered", "session"])[sums].sum()
    false = cards[cards["true"].isna()].groupby("session").size()
    table["false"] = [0 if covered else int(false.get(session, 0)) for covered, session in table.index]
    for covered in table.index.get_level_values("covered").unique():
        table.loc[(covered, ALL), :] = table.loc[covered].sum()
    return table.astype(int).sort_index(level="covered", sort_remaining=False)
