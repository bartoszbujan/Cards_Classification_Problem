"""Porównanie rozpoznawania kart z korekcją perspektywy i bez niej (E5, F10-T2)."""

from __future__ import annotations

import pandas as pd

from cardvision.evaluation.own_report import ALL, wilson_interval

ANGLE_LABELS = ("0–15°", "15–30°", "30–45°", ">45°")   # przedziały z sekcji 11.2 planu
ANGLE_EDGES = (0, 15, 30, 45, 90)

# wariant -> (model, czy prostować wycinek)
VARIANTS = {"P": ("rectified", True), "B": ("box_crop", False), "P_crop": ("rectified", False)}


def angle_bin(angles: pd.Series) -> pd.Series:
    """Przedział kąta; granica należy do wyższego przedziału, tylko 45° do >45°."""
    return pd.cut(angles, ANGLE_EDGES, right=False, labels=ANGLE_LABELS).astype(str)


def accuracy_table(cards: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Dokładność wariantów w grupach ``by``: średnia, odchylenie i skrajne wartości z ziaren.

    ``cards`` ma wiersz na kartę, wariant i ziarno (kolumny ``variant``, ``seed``, ``correct``).
    Przedział Wilsona dotyczy ``n`` kart i średniej liczby poprawnych: powtórzenia tych samych
    kart przez kolejne ziarna nie są niezależne, więc nie zwiększają próby.
    """
    keys = [*by, "variant"]
    per_seed = cards.groupby([*keys, "seed"], sort=False)["correct"].agg(["sum", "size"]).reset_index()
    per_seed["accuracy"] = per_seed["sum"] / per_seed["size"]
    rows = []
    for key, g in per_seed.groupby(keys, sort=False):
        n = int(g["size"].iloc[0])
        if (g["size"] != n).any():
            raise ValueError(f"Ziarna mają różne liczby kart: {key}")
        low, high = wilson_interval(round(g["sum"].mean()), n)
        rows.append({**dict(zip(keys, key, strict=True)), "n": n, "mean": g["accuracy"].mean(),
                     "std": g["accuracy"].std(), "min": g["accuracy"].min(),
                     "max": g["accuracy"].max(), "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def with_total(cards: pd.DataFrame, column: str) -> pd.DataFrame:
    """Wiersze powtórzone z ``column`` = razem, żeby tabela miała też sumę grup."""
    return pd.concat([cards, cards.assign(**{column: ALL})], ignore_index=True)


def decide(cards: pd.DataFrame) -> dict:
    """Reguła E5 na kartach strojenia: korekcja zostaje, jeśli jej najsłabsze ziarno jest lepsze
    od najlepszego bez korekcji; w przeciwnym razie o wyborze decyduje koszt czasu."""
    acc = cards.groupby(["variant", "seed"])["correct"].mean()
    p, b = acc["P"], acc["B"]
    verdict = ("korekcja" if p.min() > b.max() else
               "bez korekcji" if b.min() > p.max() else "bez wyraźnej różnicy")
    return {"cards": len(cards) // len(acc), "P": p.to_dict(), "B": b.to_dict(), "result": verdict}
