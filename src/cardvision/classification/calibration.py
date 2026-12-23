"""Kalibracja pewności klasyfikatora (plan, sekcje 9.2 i 9.3).

Pomiar: koszyki pewności, ECE i wykres niezawodności. Korekta: temperature scaling, czyli
dzielenie logitów przez jedną liczbę ``T`` dobraną na zbiorze walidacyjnym.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp


@dataclass(frozen=True)
class ReliabilityBin:
    """Koszyk pewności ``(lower, upper]``; dla pustego średnie są ``None``."""

    lower: float
    upper: float
    count: int
    confidence: float | None
    accuracy: float | None


def reliability_bins(confidence, correct, n_bins: int = 10) -> list[ReliabilityBin]:
    """Średnia pewność i rzeczywista dokładność w koszykach równej szerokości."""
    if n_bins < 1:
        raise ValueError(f"n_bins musi być >= 1, jest {n_bins}")
    conf = np.asarray(confidence, dtype=np.float64)
    ok = np.asarray(correct, dtype=bool)
    if conf.ndim != 1 or conf.shape != ok.shape or conf.size == 0:
        raise ValueError(f"Oczekiwano dwóch niepustych wektorów tej samej długości, "
                         f"jest {conf.shape} i {ok.shape}")
    # suma softmaxu we float32 potrafi minimalnie przekroczyć 1
    if not ((conf >= 0) & (conf <= 1 + 1e-6)).all():
        raise ValueError("Pewność poza [0, 1]")

    edges = np.linspace(0, 1, n_bins + 1)
    # pewność 0 należy do pierwszego koszyka, mimo że przedziały są otwarte z lewej
    index = np.clip(np.searchsorted(edges, conf, side="left") - 1, 0, n_bins - 1)
    bins = []
    for i in range(n_bins):
        mask = index == i
        count = int(mask.sum())
        bins.append(ReliabilityBin(
            float(edges[i]), float(edges[i + 1]), count,
            float(conf[mask].mean()) if count else None,
            float(ok[mask].mean()) if count else None))
    return bins


def expected_calibration_error(bins: list[ReliabilityBin]) -> float:
    """Średnia różnica między pewnością a dokładnością, ważona licznością koszyków."""
    total = sum(b.count for b in bins)
    return sum(b.count * abs(b.accuracy - b.confidence) for b in bins if b.count) / total


def calibration_report(log_probs: np.ndarray, y_true, n_bins: int = 10) -> dict[str, Any]:
    """Miary kalibracji dla log-prawdopodobieństw ``[N, K]``; pewność to maksimum softmax."""
    log_probs = np.asarray(log_probs, dtype=np.float64)
    y_true = np.asarray(y_true)
    if log_probs.ndim != 2 or y_true.shape != (len(log_probs),):
        raise ValueError(f"Niezgodne kształty: {log_probs.shape} i {y_true.shape}")
    confidence = np.exp(log_probs.max(axis=1))
    correct = log_probs.argmax(axis=1) == y_true
    bins = reliability_bins(confidence, correct, n_bins)
    return {
        "accuracy": float(correct.mean()),
        "mean_confidence": float(confidence.mean()),
        "ece": expected_calibration_error(bins),
        "nll": float(-log_probs[np.arange(len(y_true)), y_true].mean()),
        "bins": [asdict(b) for b in bins],
    }


def apply_temperature(log_probs: np.ndarray, temperature: float) -> np.ndarray:
    """Log-prawdopodobieństwa po podzieleniu logitów przez ``temperature``.

    Log-softmax różni się od logitów o stałą w wierszu, więc surowe logity nie są potrzebne.
    """
    if not 0 < temperature < np.inf:
        raise ValueError(f"Temperatura musi być dodatnia, jest {temperature}")
    scaled = np.asarray(log_probs, dtype=np.float64) / temperature
    return scaled - logsumexp(scaled, axis=1, keepdims=True)


def fit_temperature(log_probs: np.ndarray, y_true, bounds: tuple[float, float] = (0.05, 20.0)
                    ) -> float:
    """Temperatura o najmniejszym NLL; szukana w skali logarytmicznej."""
    rows, y_true = np.arange(len(log_probs)), np.asarray(y_true)

    def nll(log_t: float) -> float:
        return -apply_temperature(log_probs, np.exp(log_t))[rows, y_true].mean()

    result = minimize_scalar(nll, bounds=np.log(bounds), method="bounded",
                             options={"xatol": 1e-6})
    temperature = float(np.exp(result.x))
    # minimum na granicy: np. przy samych trafieniach NLL maleje bez końca wraz z T
    if min(temperature / bounds[0], bounds[1] / temperature) < 1.01:
        raise ValueError(f"Brak minimum NLL w przedziale {bounds}, T = {temperature:.3f}")
    return temperature


def plot_reliability(panels: dict[str, dict[str, Any]], path: str | Path) -> Path:
    """Wykresy niezawodności z licznością koszyków; ``panels`` to tytuł -> raport."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(panels), figsize=(4.5 * len(panels), 6), sharex=True,
                             sharey="row", squeeze=False, layout="constrained",
                             gridspec_kw={"height_ratios": [3, 1]})
    for (title, report), (ax, ax_n) in zip(panels.items(), axes.T):
        bins = [b for b in report["bins"] if b["count"]]
        left = [b["lower"] for b in bins]
        width = [b["upper"] - b["lower"] for b in bins]
        ax.bar(left, [b["accuracy"] for b in bins], width, align="edge", color="#9ecae1",
               edgecolor="white", label="dokładność w koszyku")
        ax.plot([0, 1], [0, 1], "--", color="0.4", linewidth=1, label="idealna kalibracja")
        ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "o-",
                color="#08519c", markersize=4, label="dokładność przy średniej pewności")
        ax.set(xlim=(0, 1), ylim=(0, 1.02))
        ax.set_title(f"{title}\nECE = {report['ece']:.3f}".replace(".", ","), fontsize=11)
        ax_n.bar(left, [b["count"] for b in bins], width, align="edge", color="0.6",
                 edgecolor="white")
        ax_n.set_xlabel("pewność")
    axes[0, 0].set_ylabel("dokładność")
    axes[1, 0].set_ylabel("liczba obrazów")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path
