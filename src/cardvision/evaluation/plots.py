"""Wykresy do pracy: wspólny styl i zapis do PDF oraz PNG (F9-T2).

Wykresy nie mają tytułu - w pracy tytuł stoi nad obiektem jako podpis dokumentu.
Rozmiary są dobrane tak, żeby po wstawieniu bez skalowania czcionka pasowała do tekstu.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter, MaxNLocator  # noqa: E402

WIDTH = 6.3          # cale; szerokość kolumny tekstu na A4 przy marginesach 2,5 cm
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
# kolejność dobrana pod rozróżnialność przy zaburzeniach widzenia barw - nie zmieniać
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
LINE_STYLES = ("-", "--", "-.", ":")   # rozróżnienie także na wydruku czarno-białym

STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 11, "axes.labelsize": 11, "legend.fontsize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 1.5,
    "pdf.fonttype": 42,   # czcionki osadzone jako TrueType, tekst w PDF da się zaznaczyć
}


def decimal_comma(value: float, digits: int) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def _comma_axis(axis) -> None:
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))


def _color(i: int) -> str:
    if i >= len(COLORS):
        raise ValueError(f"Najwyżej {len(COLORS)} serii na wykresie")
    return COLORS[i]


def _errors(std: Sequence[float]) -> list[float]:
    # odchylenie z jednego ziarna nie istnieje (NaN) - słupek błędu znika
    return [0.0 if s is None or math.isnan(s) else s for s in std]


def _save(fig, path: Path) -> list[Path]:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pdf, png = path.with_name(path.name + ".pdf"), path.with_name(path.name + ".png")
    # bez daty w metadanych: ten sam raport daje ten sam plik i nie zaśmieca historii gita
    fig.savefig(pdf, metadata={"CreationDate": None})
    fig.savefig(png, dpi=300)
    plt.close(fig)
    return [pdf, png]


def scatter(points: list[dict], xlabel: str, ylabel: str, path: Path) -> list[Path]:
    """Punkty ``{label, x, y, x_std, y_std}`` podpisane nazwą wariantu, z odchyleniem."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(WIDTH, 3.7), layout="constrained")
        xs = [p["x"] for p in points]
        ax.errorbar(xs, [p["y"] for p in points], xerr=_errors([p["x_std"] for p in points]),
                    yerr=_errors([p["y_std"] for p in points]), fmt="o", markersize=7,
                    color=COLORS[0], ecolor=MUTED, elinewidth=1, capsize=3)
        middle = (min(xs) + max(xs)) / 2
        for p in points:
            left = p["x"] > middle   # podpis w stronę środka, żeby nie wyszedł poza osie
            ax.annotate(p["label"], (p["x"], p["y"]), xytext=(-9 if left else 9, 6),
                        textcoords="offset points", ha="right" if left else "left")
        ax.margins(0.12, 0.18)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        _comma_axis(ax.xaxis)
        _comma_axis(ax.yaxis)
        return _save(fig, path)


def curves(series: list[dict], panels: list[tuple[str, str]], path: Path) -> list[Path]:
    """Krzywe uczenia; ``series`` to ``{label, logs}``, a ``logs`` to tabele z kolejnych ziaren.

    Każde ziarno ma osobną linię: early stopping kończy przebiegi w różnych epokach, więc
    średnia liczyłaby pod koniec inną grupę przebiegów niż na początku.
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(panels), figsize=(WIDTH, 3.4), layout="constrained",
                                 squeeze=False)
        handles = []
        for ax, (column, ylabel) in zip(axes[0], panels, strict=True):
            handles = []
            for i, s in enumerate(series):
                for log in s["logs"]:
                    line, = ax.plot(log["epoch"], log[column], color=_color(i),
                                    linestyle=LINE_STYLES[i % len(LINE_STYLES)],
                                    marker="o" if len(log) == 1 else None, markersize=5,
                                    alpha=0.85)
                handles.append(line)
            ax.set(xlabel="epoka", ylabel=ylabel)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            _comma_axis(ax.yaxis)
        if len(series) > 1:
            fig.legend(handles, [s["label"] for s in series], loc="outside upper center",
                       ncols=min(3, len(series)))
        return _save(fig, path)


def bars(groups: list[str], series: list[dict], ylabel: str, path: Path,
         digits: int = 1) -> list[Path]:
    """Słupki pogrupowane według wariantu; ``series`` to ``{label, mean, std}``."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(WIDTH, 3.7), layout="constrained")
        width = min(0.38, 0.8 / len(series))
        x = np.arange(len(groups))
        for i, s in enumerate(series):
            pos = x + (i - (len(series) - 1) / 2) * width
            std = _errors(s["std"])
            ax.bar(pos, s["mean"], width * 0.94, yerr=std, color=_color(i), label=s["label"],
                   error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 2})
            for px, mean, err in zip(pos, s["mean"], std, strict=True):
                ax.annotate(decimal_comma(mean, digits), (px, mean + err), xytext=(0, 2),
                            textcoords="offset points", ha="center", fontsize=8.5)
        # nazwa z wielkością zbioru w dwóch wierszach - w jednym sąsiednie podpisy nachodzą na siebie
        ax.set_xticks(x, [g.replace(", ", "\n") for g in groups])
        ax.tick_params(axis="x", length=0, labelcolor=INK)
        ax.grid(axis="x", visible=False)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
        _comma_axis(ax.yaxis)
        if len(series) > 1:
            fig.legend(loc="outside upper center", ncols=len(series))
        return _save(fig, path)


def bars_h(groups: list[str], series: list[dict], xlabel: str, path: Path,
           digits: int = 0) -> list[Path]:
    """Słupki poziome dla wielu grup o dłuższych nazwach; pierwsza grupa na górze."""
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(WIDTH, 0.8 + 0.42 * len(groups)), layout="constrained")
        height = 0.8 / len(series)
        y = np.arange(len(groups))
        for i, s in enumerate(series):
            pos = y + (i - (len(series) - 1) / 2) * height
            ax.barh(pos, s["mean"], height * 0.92, color=_color(i), label=s["label"])
            for py, mean in zip(pos, s["mean"], strict=True):
                ax.annotate(decimal_comma(mean, digits), (mean, py), xytext=(3, 0),
                            textcoords="offset points", va="center", fontsize=8.5)
        ax.set_yticks(y, groups)
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel(xlabel)
        ax.set_xlim(left=0)
        if len(series) > 1:
            fig.legend(loc="outside upper center", ncols=len(series))
        return _save(fig, path)


def confusion(panels: list[dict], labels: list[str], path: Path) -> list[Path]:
    """Macierze pomyłek obok siebie; ``panels`` to ``{label, cm}``, w polach liczby obrazów."""
    single = len(panels) == 1
    size = (WIDTH * 0.8, WIDTH * 0.74) if single else (WIDTH, WIDTH / len(panels) + 0.5)
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, axes = plt.subplots(1, len(panels), figsize=size, layout="constrained", squeeze=False)
        for i, (ax, panel) in enumerate(zip(axes[0], panels, strict=True)):
            cm = np.asarray(panel["cm"])
            share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            # pierwiastek: przy ponad 90% na przekątnej rzadkie pomyłki byłyby niewidoczne
            ax.imshow(np.sqrt(share), cmap="Blues", vmin=0, vmax=1)
            for r, c in zip(*np.nonzero(cm)):
                ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=8.5,
                        color="white" if share[r, c] > 0.3 else INK)
            ax.set_xticks(range(len(labels)), labels)
            ax.set_yticks(range(len(labels)), labels)
            ax.tick_params(length=0, labelcolor=INK)
            ax.set_xlabel("predykcja")
            if i == 0:
                ax.set_ylabel("prawda")
            if not single:
                ax.set_title(panel["label"], fontsize=11)
        return _save(fig, path)


def reliability(panels: list[dict], path: Path) -> list[Path]:
    """Wykresy niezawodności obok siebie; ``panels`` to ``{label, bins, ece}``, koszyki jako słowniki."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, len(panels), figsize=(WIDTH, 4.4), sharex=True, sharey="row",
                                 squeeze=False, layout="constrained", height_ratios=[3, 1])
        for panel, (ax, ax_n) in zip(panels, axes.T, strict=True):
            bins = [b for b in panel["bins"] if b["count"]]
            left = [b["lower"] for b in bins]
            width = [b["upper"] - b["lower"] for b in bins]
            ax.bar(left, [b["accuracy"] for b in bins], width, align="edge", color=COLORS[0],
                   alpha=0.35, edgecolor="white", label="dokładność w koszyku")
            ax.plot([0, 1], [0, 1], "--", color=MUTED, linewidth=1, label="idealna kalibracja")
            ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "o-",
                    color=COLORS[0], markersize=4, label="dokładność przy średniej pewności")
            ax.set(xlim=(0, 1), ylim=(0, 1.03))
            ax.set_title(f"{panel['label']}, ECE = {decimal_comma(panel['ece'], 3)}", fontsize=11)
            ax_n.bar(left, [b["count"] for b in bins], width, align="edge", color=AXIS,
                     edgecolor="white")
            ax_n.set_xlabel("pewność")
            _comma_axis(ax.yaxis)
            _comma_axis(ax_n.xaxis)
        axes[0, 0].set_ylabel("dokładność")
        axes[1, 0].set_ylabel("liczba obrazów")
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3,
                   fontsize=9, columnspacing=1)
        return _save(fig, path)


def risk_coverage(panels: list[dict], target_risk: float, path: Path) -> list[Path]:
    """Krzywe ryzyko-pokrycie w procentach; ``panels`` to ``{label, curves}``.

    Krzywa to ``{label, coverage, risk, point}``, a ``point`` to ``(pokrycie, ryzyko, próg, wybrany)``
    albo ``None``, gdy żaden próg nie spełnia celu. Wybrana miara ma pełny punkt.
    """
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(panels), figsize=(WIDTH, 3.5), sharey=True, squeeze=False,
                                 layout="constrained")
        handles = []
        for panel, ax in zip(panels, axes[0], strict=True):
            handles = []
            for i, c in enumerate(panel["curves"]):
                line, = ax.plot(c["coverage"], c["risk"], color=_color(i), linestyle=LINE_STYLES[i])
                handles.append(line)
                if c["point"]:
                    x, y, threshold, selected = c["point"]
                    ax.plot(x, y, "o", color=_color(i), markersize=7,
                            markerfacecolor=_color(i) if selected else "white",
                            zorder=4 if selected else 3)
                    if selected:
                        ax.annotate(f"próg {decimal_comma(threshold, 2)}", (x, y), xytext=(-8, 9),
                                    textcoords="offset points", ha="right")
            handles.append(ax.axhline(target_risk, color=MUTED, linestyle=":", linewidth=1))
            ax.set(xlim=(0, 101), xlabel="pokrycie [%]")
            ax.set_ylim(bottom=0)
            ax.set_title(panel["label"], fontsize=11)
            _comma_axis(ax.yaxis)
        axes[0, 0].set_ylabel("błędy wśród przyjętych [%]")
        fig.legend(handles, [c["label"] for c in panels[0]["curves"]] + ["cel"],
                   loc="outside upper center", ncols=len(handles))
        return _save(fig, path)


def levels(panels: list[dict], names: list[str], ylabel: str, limit: float, path: Path) -> list[Path]:
    """Wynik na kolejnych poziomach trudności; ``panels`` to ``{label, levels, values}`` (values: serie)."""
    markers = "os^D"
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(panels), figsize=(WIDTH, 3.4), sharey=True, squeeze=False,
                                 layout="constrained")
        for panel, ax in zip(panels, axes[0], strict=True):
            x = range(len(panel["levels"]))
            for i, (name, values) in enumerate(zip(names, panel["values"], strict=True)):
                ax.plot(x, values, color=_color(i), linestyle=LINE_STYLES[i], marker=markers[i], markersize=5,
                        label=name)
            ax.axhline(limit, color=MUTED, linestyle=":", linewidth=1, label="granica")
            long = len(panels) > 1   # w wąskich panelach podpisy poziomów zachodziłyby na siebie
            ax.set_xticks(x, panel["levels"], rotation=60 if long else 0)
            ax.set_xlabel(panel["label"])
            ax.set_ylim(-3, 103)
        axes[0, 0].set_ylabel(ylabel)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=len(names) + 1,
                   fontsize=9, columnspacing=1.2)
        return _save(fig, path)


def dual_axis(x: Sequence[float], xlabel: str, left: dict, right: dict, path: Path) -> list[Path]:
    """Dwie miary w funkcji jednego parametru; ``left`` i ``right`` to ``{label, mean, std}``."""
    order = np.argsort(x)
    xs = np.asarray(x, float)[order]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(WIDTH, 3.7), layout="constrained")
        other = ax.twinx()
        other.grid(False)
        other.spines["right"].set_visible(True)
        handles = []
        for axis, s, i, marker in ((ax, left, 0, "o"), (other, right, 1, "s")):
            handles.append(axis.errorbar(
                xs, np.asarray(s["mean"], float)[order],
                yerr=np.asarray(_errors(s["std"]))[order], color=_color(i), marker=marker,
                linestyle=LINE_STYLES[i], markersize=6, capsize=3, elinewidth=1))
            axis.set_ylabel(s["label"])
            _comma_axis(axis.yaxis)
        ax.set_xlabel(xlabel)
        ax.set_xticks(xs)
        _comma_axis(ax.xaxis)
        fig.legend(handles, [f"{left['label']} (lewa oś)", f"{right['label']} (prawa oś)"],
                   loc="outside upper center", ncols=2)
        return _save(fig, path)


def confusion_map(cm: np.ndarray, labels: list[str], path: Path) -> list[Path]:
    """Duża macierz pomyłek (52×52) jako mapa cieplna bez liczb; skala jak w ``confusion``."""
    cm = np.asarray(cm)
    share = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, ax = plt.subplots(figsize=(WIDTH, WIDTH), layout="constrained")
        ax.imshow(np.sqrt(share), cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=6)
        ax.set_yticks(range(len(labels)), labels, fontsize=6)
        ax.tick_params(length=0, labelcolor=INK)
        # granice kolorów: pomyłka figury zostaje w bloku na przekątnej
        for edge in range(13, len(labels), 13):
            ax.axhline(edge - 0.5, color=AXIS, linewidth=0.6)
            ax.axvline(edge - 0.5, color=AXIS, linewidth=0.6)
        ax.set_xlabel("predykcja")
        ax.set_ylabel("prawda")
        return _save(fig, path)


def image_grid(tiles: list[tuple[np.ndarray, str, str]], path: Path, cols: int) -> list[Path]:
    """Obrazy RGB z dwoma wierszami podpisu: ``(obraz, wiersz 1, wiersz 2)``."""
    rows = -(-len(tiles) // cols)
    cell = WIDTH / cols
    with plt.rc_context({**STYLE, "axes.grid": False}):
        fig, axes = plt.subplots(rows, cols, figsize=(WIDTH, rows * (cell + 0.4)),
                                 layout="constrained", squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, (image, first, second) in zip(axes.flat, tiles):
            ax.imshow(image)
            ax.set_title(f"{first}\n{second}", fontsize=8.5)
        return _save(fig, path)
