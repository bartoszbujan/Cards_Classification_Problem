"""Metryki klasyfikacji kart (sekcja 10.2 planu).

Wejście to indeksy kart 0-51 w kolejności z ``labels.py`` (prawda i predykcja) oraz,
dla top-k, macierz wyników ``[N, 52]`` - logity, log-prawdopodobieństwa albo
prawdopodobieństwa, bo liczy się tylko ich kolejność.

Klasa bez żadnej predykcji ma precision 0, a klasa bez przykładów - recall 0 (tak jak
``zero_division=0`` w scikit-learn). Macro-F1 jest średnią po klasach, które występują
w prawdzie albo w predykcjach - klasa nieobecna w obu nie zaniża wyniku.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from cardvision.labels import CARDS, NUM_CLASSES, NUM_RANKS, RED_SUITS, SUITS

_RED = np.array([s in RED_SUITS for s in SUITS])


def _as_indices(y) -> np.ndarray:
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"Oczekiwano wektora indeksów, kształt {y.shape}")
    if y.size and (y.min() < 0 or y.max() >= NUM_CLASSES):
        raise ValueError(f"Indeksy kart poza zakresem 0-{NUM_CLASSES - 1}")
    return y.astype(np.int64)


def as_pair(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    """Sprawdzona para wektorów indeksów kart (prawda, predykcja) o tej samej długości."""
    y_true, y_pred = _as_indices(y_true), _as_indices(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError(f"Różne długości: {len(y_true)} i {len(y_pred)}")
    if len(y_true) == 0:
        raise ValueError("Pusty zbiór predykcji")
    return y_true, y_pred


def ranks_of(y) -> np.ndarray:
    return _as_indices(y) % NUM_RANKS


def suits_of(y) -> np.ndarray:
    return _as_indices(y) // NUM_RANKS


def accuracy(y_true, y_pred) -> float:
    y_true, y_pred = as_pair(y_true, y_pred)
    return float((y_true == y_pred).mean())


def rank_accuracy(y_true, y_pred) -> float:
    """Dokładność figury z pominięciem koloru."""
    y_true, y_pred = as_pair(y_true, y_pred)
    return float((ranks_of(y_true) == ranks_of(y_pred)).mean())


def suit_accuracy(y_true, y_pred) -> float:
    """Dokładność koloru z pominięciem figury."""
    y_true, y_pred = as_pair(y_true, y_pred)
    return float((suits_of(y_true) == suits_of(y_pred)).mean())


def color_accuracy(y_true, y_pred) -> float:
    """Dokładność barwy karty: czerwona kontra czarna."""
    y_true, y_pred = as_pair(y_true, y_pred)
    return float((_RED[suits_of(y_true)] == _RED[suits_of(y_pred)]).mean())


def suit_errors(y_true, y_pred) -> dict[str, int]:
    """Pomyłki koloru w podziale na pomyłki w obrębie barwy (♥↔♦, ♠↔♣) i poprzez barwę."""
    y_true, y_pred = as_pair(y_true, y_pred)
    st, sp = suits_of(y_true), suits_of(y_pred)
    wrong = st != sp
    same = wrong & (_RED[st] == _RED[sp])
    return {"suit_errors": int(wrong.sum()), "same_color": int(same.sum()),
            "cross_color": int((wrong & ~same).sum())}


def top_k_accuracy(y_true, scores, k: int = 3) -> float:
    """Czy prawdziwa karta jest wśród ``k`` kart o najwyższym wyniku."""
    y_true = _as_indices(y_true)
    scores = np.asarray(scores)
    if scores.shape != (len(y_true), NUM_CLASSES):
        raise ValueError(f"Oczekiwano wyników [{len(y_true)}, {NUM_CLASSES}], kształt {scores.shape}")
    if not 1 <= k <= NUM_CLASSES:
        raise ValueError(f"k poza zakresem 1-{NUM_CLASSES}: {k}")
    # stabilne sortowanie: przy remisach o kolejności decyduje indeks klasy, wynik powtarzalny
    top = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return float((top == y_true[:, None]).any(axis=1).mean())


def per_class(y_true, y_pred) -> pd.DataFrame:
    """Precision, recall, F1 i liczność dla każdej z 52 kart (do ``per_class.csv``)."""
    y_true, y_pred = as_pair(y_true, y_pred)
    support = np.bincount(y_true, minlength=NUM_CLASSES)
    predicted = np.bincount(y_pred, minlength=NUM_CLASSES)
    tp = np.bincount(y_true[y_true == y_pred], minlength=NUM_CLASSES)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        denom = precision + recall
        f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    return pd.DataFrame({"card": CARDS, "precision": precision, "recall": recall, "f1": f1,
                         "support": support, "predicted": predicted})


def macro_f1(y_true, y_pred) -> float:
    table = per_class(y_true, y_pred)
    present = (table["support"] > 0) | (table["predicted"] > 0)
    return float(table.loc[present, "f1"].mean())


def classification_summary(y_true, y_pred, scores=None) -> dict[str, Any]:
    """Wszystkie metryki z sekcji 10.2 w jednym słowniku (do ``summary.json``)."""
    out = {
        "n": len(_as_indices(y_true)),
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred),
        "rank_accuracy": rank_accuracy(y_true, y_pred),
        "suit_accuracy": suit_accuracy(y_true, y_pred),
        "color_accuracy": color_accuracy(y_true, y_pred),
        **suit_errors(y_true, y_pred),
    }
    if scores is not None:
        out["top3_accuracy"] = top_k_accuracy(y_true, scores, 3)
    return out
