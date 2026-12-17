"""Macierze pomyłek 52×52, 13×13 (figura) i 4×4 (kolor) - sekcja 10.4 planu.

Wiersze to klasy prawdziwe, kolumny - przewidziane. Wejście jak w ``metrics_cls``:
indeksy kart 0-51.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from cardvision.evaluation.metrics_cls import as_pair, ranks_of, suits_of
from cardvision.labels import (
    CARDS,
    NUM_CLASSES,
    NUM_RANKS,
    NUM_SUITS,
    RANKS,
    SUIT_SYMBOLS,
    SUITS,
    card_display,
)

CARD_LABELS = [card_display(c) for c in CARDS]
RANK_LABELS = list(RANKS)
SUIT_LABELS = [SUIT_SYMBOLS[s] for s in SUITS]


def confusion_matrix(y_true, y_pred, num_classes: int) -> np.ndarray:
    y_true, y_pred = np.asarray(y_true, np.int64), np.asarray(y_pred, np.int64)
    if len(y_true) != len(y_pred):
        raise ValueError(f"Różne długości: {len(y_true)} i {len(y_pred)}")
    for y in (y_true, y_pred):
        if y.size and (y.min() < 0 or y.max() >= num_classes):
            raise ValueError(f"Indeksy poza zakresem 0-{num_classes - 1}")
    flat = np.bincount(y_true * num_classes + y_pred, minlength=num_classes**2)
    return flat.reshape(num_classes, num_classes)


def card_confusion(y_true, y_pred) -> np.ndarray:
    y_true, y_pred = as_pair(y_true, y_pred)
    return confusion_matrix(y_true, y_pred, NUM_CLASSES)


def rank_confusion(y_true, y_pred) -> np.ndarray:
    y_true, y_pred = as_pair(y_true, y_pred)
    return confusion_matrix(ranks_of(y_true), ranks_of(y_pred), NUM_RANKS)


def suit_confusion(y_true, y_pred) -> np.ndarray:
    y_true, y_pred = as_pair(y_true, y_pred)
    return confusion_matrix(suits_of(y_true), suits_of(y_pred), NUM_SUITS)


def top_confusions(cm: np.ndarray, labels: list[str], n: int = 10) -> list[tuple[str, str, int]]:
    """Najczęstsze pomyłki (prawda, predykcja, liczba) - poza przekątną, malejąco."""
    off = cm.copy()
    np.fill_diagonal(off, 0)
    rows, cols = np.nonzero(off)
    order = np.lexsort((cols, rows, -off[rows, cols]))[:n]
    return [(labels[rows[i]], labels[cols[i]], int(off[rows[i], cols[i]])) for i in order]


def normalize_rows(cm: np.ndarray) -> np.ndarray:
    """Każdy wiersz jako odsetek przykładów danej klasy; wiersz bez przykładów zostaje zerowy."""
    sums = cm.sum(axis=1, keepdims=True)
    return np.divide(cm, sums, out=np.zeros(cm.shape, float), where=sums > 0)


def plot_confusion(cm: np.ndarray, labels: list[str], path: str | Path, title: str = "",
                   normalize: bool = False, annotate: bool | None = None) -> Path:
    """Mapa cieplna macierzy pomyłek zapisana do PNG lub PDF.

    ``annotate`` domyślnie włączone dla małych macierzy (13×13, 4×4); przy 52×52 liczby
    w komórkach byłyby nieczytelne.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = normalize_rows(cm) if normalize else cm
    k = len(labels)
    annotate = k <= 13 if annotate is None else annotate
    size = max(4.0, 0.22 * k + 1.5)
    fig, ax = plt.subplots(figsize=(size, size * 0.9))
    im = ax.imshow(data, cmap="Blues", vmin=0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    font = 10 if k <= 13 else 6
    ax.set_xticks(range(k), labels, fontsize=font, rotation=90 if k > 13 else 0)
    ax.set_yticks(range(k), labels, fontsize=font)
    ax.set_xlabel("predykcja")
    ax.set_ylabel("prawda")
    if title:
        ax.set_title(title)
    if annotate:
        threshold = data.max() / 2 if data.max() > 0 else 1
        for i in range(k):
            for j in range(k):
                if cm[i, j]:
                    text = f"{data[i, j]:.2f}" if normalize else str(cm[i, j])
                    ax.text(j, i, text, ha="center", va="center", fontsize=font - 1,
                            color="white" if data[i, j] > threshold else "black")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
