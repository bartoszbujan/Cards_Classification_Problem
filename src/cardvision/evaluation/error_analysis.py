"""Analiza błędów klasyfikacji z zapisanych predykcji (F9-T9, pytania z sekcji 10.4 planu).

Wejściem jest lista tabel z ``predictions_<zbiór>.csv``, po jednej na ziarno, z tymi samymi
obrazami w tej samej kolejności.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from cardvision.labels import CARDS, card_color, card_to_rank_suit


def _merge(runs: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Wszystkie predykcje razem, z rozbiciem kart na figurę, kolor i barwę."""
    for run in runs[1:]:
        if list(run["file"]) != list(runs[0]["file"]):
            raise ValueError("Przebiegi mają różne obrazy albo inną ich kolejność")
    out = pd.concat([run.assign(seed_no=i) for i, run in enumerate(runs)], ignore_index=True)
    for side in ("true", "pred"):
        pairs = [card_to_rank_suit(c) for c in out[side]]
        out[f"{side}_rank"] = [r for r, _ in pairs]
        out[f"{side}_suit"] = [s for _, s in pairs]
        out[f"{side}_color"] = [card_color(c) for c in out[side]]
    return out


def error_kinds(runs: Sequence[pd.DataFrame]) -> dict[str, int]:
    """Liczba błędów według rodzaju, łącznie ze wszystkich ziaren."""
    p = _merge(runs)
    rank = p["true_rank"] != p["pred_rank"]
    suit = p["true_suit"] != p["pred_suit"]
    color = p["true_color"] != p["pred_color"]
    return {"predictions": len(p), "errors": int((rank | suit).sum()),
            "rank_only": int((rank & ~suit).sum()), "suit_only": int((suit & ~rank).sum()),
            "both": int((rank & suit).sum()),
            "suit_same_color": int((suit & ~color).sum()), "suit_cross_color": int(color.sum())}


def confused_pairs(runs: Sequence[pd.DataFrame], level: str) -> pd.DataFrame:
    """Pary mylonych figur, kolorów albo kart bez względu na kierunek.

    ``images`` to liczba różnych obrazów - jeden obraz mylony w trzech ziarnach daje 3 błędy.
    """
    suffix = {"rank": "_rank", "suit": "_suit", "card": ""}[level]
    p = _merge(runs)
    wrong = p[p[f"true{suffix}"] != p[f"pred{suffix}"]]
    pair = [" ".join(sorted(x)) for x in zip(wrong[f"true{suffix}"], wrong[f"pred{suffix}"],
                                            strict=True)]
    table = (wrong.assign(pair=pair).groupby("pair")
             .agg(errors=("file", "size"), images=("file", "nunique")).reset_index())
    return table.sort_values(["errors", "images", "pair"], ascending=[False, False, True],
                             ignore_index=True)


def image_errors(runs: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Obrazy błędne w co najmniej jednym ziarnie, z odpowiedziami kolejnych ziaren."""
    p = _merge(runs)
    p["wrong"] = p["true"] != p["pred"]
    table = (p.groupby("file", sort=False)
             .agg(true=("true", "first"), preds=("pred", " ".join), wrong=("wrong", "sum"),
                  mean_confidence=("confidence", "mean")).reset_index())
    table = table[table["wrong"] > 0]
    return table.sort_values(["wrong", "mean_confidence"], ascending=False, ignore_index=True)


def class_errors(runs: Sequence[pd.DataFrame], train_counts: dict[str, int]) -> pd.DataFrame:
    """Odsetek błędów każdej karty i liczba jej obrazów treningowych."""
    p = _merge(runs)
    p["wrong"] = p["true"] != p["pred"]
    table = p.groupby("true").agg(images=("file", "nunique"), errors=("wrong", "sum"),
                                  error_rate=("wrong", "mean"))
    table = table.reindex([c for c in CARDS if c in table.index]).rename_axis("card").reset_index()
    table["train_images"] = [train_counts.get(c, 0) for c in table["card"]]
    return table


def rank_correlation(a: Sequence[float], b: Sequence[float]) -> float:
    """Korelacja rang Spearmana; remisy dostają średnią rangę."""
    ranks = [pd.Series(list(x), dtype=float).rank() for x in (a, b)]
    return float(np.corrcoef(*ranks)[0, 1])
