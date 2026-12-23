"""Odrzucanie niepewnych rozpoznań: miary pewności, krzywa ryzyko-pokrycie i wybór progu.

Pokrycie to odsetek kart, dla których pada odpowiedź, a ryzyko - odsetek błędów wśród nich
(plan, sekcja 9.4).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from cardvision.evaluation.own_report import wilson_interval

# maksimum softmax albo różnica między dwiema najbardziej prawdopodobnymi klasami
MEASURES = ("max", "margin")
MEASURE_LABELS = {"max": "maksimum softmax", "margin": "margines dwóch najlepszych"}


def confidence_score(probs: np.ndarray, measure: str = "max") -> np.ndarray:
    """Pewność każdego wiersza prawdopodobieństw ``[N, K]``."""
    if measure not in MEASURES:
        raise ValueError(f"Nieznana miara pewności {measure!r}; dostępne: {MEASURES}")
    top = np.sort(np.asarray(probs), axis=1)[:, ::-1]
    return top[:, 0] if measure == "max" else top[:, 0] - top[:, 1]


def _as_pair(scores, correct) -> tuple[np.ndarray, np.ndarray]:
    scores, correct = np.asarray(scores, dtype=np.float64), np.asarray(correct, dtype=bool)
    if scores.ndim != 1 or scores.shape != correct.shape or scores.size == 0:
        raise ValueError(f"Oczekiwano dwóch niepustych wektorów tej samej długości, "
                         f"jest {scores.shape} i {correct.shape}")
    return scores, correct


def risk_coverage_curve(scores, correct) -> tuple[np.ndarray, np.ndarray]:
    """Pokrycie i ryzyko dla każdego możliwego progu; równe wyniki przyjmowane są razem."""
    scores, correct = _as_pair(scores, correct)
    order = np.argsort(-scores, kind="stable")
    accepted = np.arange(1, len(scores) + 1)
    errors = np.cumsum(~correct[order])
    last = np.append(np.diff(scores[order]) != 0, True)
    return accepted[last] / len(scores), errors[last] / accepted[last]


def area_under_risk_coverage(scores, correct) -> float:
    """Średnie ryzyko po pokryciu (AURC); im mniejsze, tym lepiej miara oddziela błędy."""
    coverage, risk = risk_coverage_curve(scores, correct)
    return float((np.diff(coverage, prepend=0.0) * risk).sum())


def threshold_stats(scores, correct, threshold: float) -> dict[str, Any]:
    """Skutek przyjęcia rozpoznań o pewności co najmniej ``threshold``."""
    scores, correct = _as_pair(scores, correct)
    accepted = scores >= threshold
    n, hits = int(accepted.sum()), int(correct[accepted].sum())
    return {
        "threshold": float(threshold), "accepted": n, "coverage": n / len(scores),
        "accepted_errors": n - hits, "rejected_correct": int(correct.sum()) - hits,
        "selective_accuracy": hits / n if n else None,
        "selective_accuracy_ci95": list(wilson_interval(hits, n)) if n else None,
    }


def choose_threshold(table: list[dict[str, Any]], target: float) -> dict[str, Any] | None:
    """Najniższy próg, od którego każdy wyższy też spełnia cel; ``None``, gdy takiego nie ma.

    Warunek na wyższe progi chroni przed wyborem przypadkowego skoku krzywej. Progi, przy
    których nic nie zostało przyjęte, nie mówią nic o dokładności i są pomijane.
    """
    chosen = None
    for row in sorted(table, key=lambda r: r["threshold"], reverse=True):
        if row["selective_accuracy"] is None:
            continue
        if row["selective_accuracy"] < target:
            break
        chosen = row
    return chosen


def plot_risk_coverage(curves: dict[str, tuple[np.ndarray, np.ndarray]],
                       chosen: dict[str, dict[str, Any] | None], target: float,
                       path: str | Path, title: str = "") -> Path:
    """Krzywe ryzyko-pokrycie z zaznaczonym progiem każdej miary."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.5), layout="constrained")
    for (measure, (coverage, risk)), color, style in zip(
            curves.items(), ("#08519c", "#d95f0e"), ("-", "--")):
        ax.plot(100 * coverage, 100 * risk, style, color=color, linewidth=1.5,
                label=MEASURE_LABELS[measure])
        row = chosen.get(measure)
        if row:
            label = f"próg {row['threshold']:.2f}, pokrycie {100 * row['coverage']:.1f}%"
            ax.plot(100 * row["coverage"], 100 * (1 - row["selective_accuracy"]), "o",
                    color=color, label=label.replace(".", ","))
    ax.axhline(100 * (1 - target), color="0.4", linestyle=":", linewidth=1,
               label=f"cel: ryzyko {100 * (1 - target):g}%".replace(".", ","))
    ax.set(xlim=(0, 100), ylim=(0, None), xlabel="pokrycie [%]",
           ylabel="ryzyko: błędy wśród przyjętych [%]", title=title)
    ax.legend(loc="upper left", fontsize=8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
