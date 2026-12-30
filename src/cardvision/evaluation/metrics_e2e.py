"""Metryka end-to-end (sekcja 10.3 planu): skuteczność całego systemu na poziomie karty (F10-T1).

Karta jest poprawna, gdy została wykryta (IoU >= 0,5), dobrze rozpoznana i przyjęta powyżej
progu pewności. Wejściem są wiersze z ``pipeline_eval.match_cards``.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from cardvision.evaluation.own_report import wilson_interval
from cardvision.pipeline.result import CardStatus, FrameResult

CORRECT = "correct"
WRONG = "wrong"
REJECTED = "rejected"
MISSED = "missed"
OUTCOMES = (CORRECT, WRONG, REJECTED, MISSED)


def card_outcome(row: dict) -> str:
    """Wynik karty z anotacji; bez progu pewności każda wykryta karta jest przyjęta."""
    if row["true"] is None:
        raise ValueError("Fałszywa detekcja nie odpowiada żadnej karcie")
    if row["pred"] is None:
        return MISSED
    if row["status"] == CardStatus.UNCERTAIN:
        return REJECTED
    return CORRECT if row["pred"] == row["true"] else WRONG


def e2e_summary(rows: Iterable[dict]) -> dict:
    """Udziały wyników kart (sumują się do 1) i fałszywe detekcje; None, gdy mianownik jest zerem.

    ``false_share`` to udział fałszywych wśród wszystkich detekcji, ``false_accepted`` - liczba
    tych, które przeszły próg i trafiłyby do wyniku jako karty.
    """
    rows = list(rows)
    outcomes = [card_outcome(r) for r in rows if r["true"] is not None]
    false = [r for r in rows if r["true"] is None]
    n = len(outcomes)
    detections = n - outcomes.count(MISSED) + len(false)
    counts = {name: outcomes.count(name) for name in OUTCOMES}
    return {
        "cards": n,
        "accuracy": counts[CORRECT] / n if n else None,
        "accuracy_ci95": list(wilson_interval(counts[CORRECT], n)) if n else None,
        **counts,
        **{f"{name}_share": counts[name] / n if n else None for name in OUTCOMES[1:]},
        "false": len(false),
        "false_accepted": sum(r["status"] != CardStatus.UNCERTAIN for r in false),
        "false_share": len(false) / detections if detections else None,
    }


def latency_summary(results: Iterable[FrameResult]) -> dict[str, dict[str, float]]:
    """Mediana i 95. percentyl czasu etapów [ms]; pierwszy obraz pominięty (rozruch modeli).

    Skalowanie wejścia i NMS są częścią detekcji, a normalizacja wycinków - klasyfikacji.
    """
    results = list(results)
    results = results[1:] or results
    if not results:
        return {}
    times = {stage: [r.times_ms[stage] for r in results] for stage in results[0].times_ms}
    times["razem"] = [r.total_ms for r in results]
    return {stage: {"median": float(np.median(t)), "p95": float(np.percentile(t, 95))}
            for stage, t in times.items()}
