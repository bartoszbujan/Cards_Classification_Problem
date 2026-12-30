"""Dokładność narożników i odtwarzanie perspektywy przez detektor (F7-T12, F7-T13)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from cardvision.evaluation.metrics_det import corner_error, match_detections
from cardvision.pipeline.result import CardResult

LIMITS = (0.02, 0.05)
WHOLE = 0.995   # widoczna część, od której karta liczy się jako cała


def corner_rows(cards: Sequence[CardResult], true: np.ndarray,
                visible: Sequence[float]) -> tuple[list[dict], int]:
    """Wiersz na kartę z anotacji i liczba fałszywych detekcji.

    ``error``: None - karta nieznaleziona, nieskończoność - znaleziona bez narożników.
    ``card`` to indeks detekcji w ``cards``.
    """
    boxes = np.hstack([true.min(axis=1), true.max(axis=1)])
    matched = match_detections(boxes, [c.bbox for c in cards], [c.det_confidence for c in cards])
    found = {int(j): i for i, j in enumerate(matched) if j >= 0}
    rows = []
    for j, (corners, part) in enumerate(zip(true, visible, strict=True)):
        i = found.get(j)
        error = None if i is None else (
            np.inf if cards[i].corners is None else corner_error(cards[i].corners, corners))
        rows.append({"covered": part < WHOLE, "error": error, "card": i})
    return rows, int((matched < 0).sum())


def corner_summary(rows: Iterable[dict]) -> dict[str, dict]:
    """Liczby kart i mediana błędu osobno dla kart całych i zasłoniętych."""
    rows = list(rows)
    out = {}
    for name, covered in (("whole", False), ("covered", True)):
        errors = [r["error"] for r in rows if r["covered"] == covered]
        found = np.array([e for e in errors if e is not None], np.float64)
        known = found[np.isfinite(found)]
        out[name] = {"cards": len(errors), "found": len(found), "with_corners": len(known),
                     **{f"below_{v:.0%}": int((known < v).sum()) for v in LIMITS},
                     "median_error": float(np.median(known)) if len(known) else None}
    return out


def align(corners: np.ndarray, true: np.ndarray) -> tuple[np.ndarray, int]:
    """Narożniki z numeracją przesuniętą tak, żeby pasowały do ``true``, i to przesunięcie.

    Nieparzyste przesunięcie oznacza kartę prostowaną z obrotem o 90 stopni.
    """
    corners, true = np.asarray(corners, np.float64), np.asarray(true, np.float64)
    shift = min(range(4), key=lambda k: np.linalg.norm(np.roll(corners, k, axis=0) - true, axis=1).max())
    return np.roll(corners, shift, axis=0), shift


def convergence(corners: np.ndarray) -> tuple[float, float]:
    """Logarytm stosunku długości obu par przeciwległych boków; 0 - brak perspektywy."""
    side = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    return float(np.log(side[0] / side[2])), float(np.log(side[1] / side[3]))


def convergence_slope(pairs: Iterable[tuple[np.ndarray, np.ndarray]]) -> float:
    """Nachylenie zbieżności z detektora względem prawdziwej, z par (wykryte, prawdziwe).

    1 - perspektywa odtworzona w całości, wartość ujemna - widziana w przeciwną stronę.
    """
    found, true = [], []
    for corners, reference in pairs:
        found += convergence(align(corners, reference)[0])
        true += convergence(np.asarray(reference, np.float64))
    return float(np.polyfit(true, found, 1)[0])
