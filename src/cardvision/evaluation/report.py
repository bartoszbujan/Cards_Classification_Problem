"""Raport eksperymentu: tabela i wykresy z zapisanych przebiegów (F9-T2).

Liczby pochodzą wyłącznie z plików w katalogach przebiegów. Zawartość raportu opisuje sekcja
``report`` definicji eksperymentu:

    report:
      metrics: [val.accuracy, val.macro_f1, time.cuda, parameters]
      plots:
        - {type: scatter, name: dokladnosc_czas, x: time.cuda, y: val.accuracy}
        - {type: curves, name: krzywe, variants: [a, b]}   # bez variants: wszystkie
        - {type: confusion, name: figury, split: val, of: rank}   # suma po ziarnach
        - {type: bars, name: zbiory, metrics: [test.accuracy, own_test.accuracy]}
        - {type: dual_axis, name: rozdzielczosc, x: input_height, left: val.accuracy, right: time.cuda}
      only_seeds:   # miara zmierzona wiarygodnie tylko w części przebiegów
        train_time_s: {seeds: [43, 44], reason: powód podany pod tabelą}
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from cardvision.classification.evaluate import eval_name
from cardvision.classification.train import expand_config
from cardvision.evaluation import plots
from cardvision.evaluation.confusion import (
    RANK_LABELS,
    SUIT_LABELS,
    rank_confusion,
    suit_confusion,
)
from cardvision.labels import card_to_index
from cardvision.utils.experiment import REPO_ROOT, _git_info, _slug
from cardvision.utils.grid import eval_sets, find_completed, load_eval, plan_runs


@dataclass(frozen=True)
class Metric:
    label: str
    scale: float = 1.0
    digits: int = 1
    constant: bool = False   # cecha wariantu, nie wynik losowy - bez odchylenia


EVAL_METRICS = {
    "accuracy": Metric("Dokładność [%]", 100),
    "macro_f1": Metric("Macro-F1", digits=3),
    "rank_accuracy": Metric("Dokładność figury [%]", 100),
    "suit_accuracy": Metric("Dokładność koloru [%]", 100),
    # dokładność karty, jaką dałyby niezależne błędy figury i koloru (E3)
    "rank_suit_product": Metric("Iloczyn dokładności figury i koloru [%]", 100),
    "color_accuracy": Metric("Dokładność barwy [%]", 100),
    "top3_accuracy": Metric("Top-3 [%]", 100),
}
RUN_METRICS = {
    "best_epoch": Metric("Najlepsza epoka"),
    "epochs_run": Metric("Liczba epok"),
    "convergence_epoch": Metric("Epoka zbieżności"),
    "train_time_s": Metric("Czas treningu [s]", digits=0),
    "parameters": Metric("Parametry [mln]", 1e-6, 2, constant=True),
    "input_height": Metric("Wysokość wejścia [px]", digits=0, constant=True),
}
TIME_METRICS = {
    "time.cuda": Metric("Czas na kartę, GPU [ms]", digits=2),
    "time.cpu": Metric("Czas na kartę, CPU [ms]", digits=2),
    "memory.cuda": Metric("Pamięć GPU [MB]"),
}
SPLIT_LABELS = {"val": "walidacyjny", "test": "testowy", "own_test": "własny",
                "own_test_covered": "własny, zasłonięte", "own_test_angle": "własny, pod kątem"}
PLOT_KEYS = {"scatter": {"x", "y"}, "curves": set(), "bars": {"metrics"},
             "dual_axis": {"x", "left", "right"}, "confusion": {"split", "of"}}
PLOT_OPTIONAL = {"curves": {"variants"}, "confusion": {"variants"}}
CONFUSION = {"rank": (rank_confusion, RANK_LABELS), "suit": (suit_confusion, SUIT_LABELS)}
CONVERGENCE_MARGIN = 0.01   # 1 pp poniżej najlepszej dokładności walidacyjnej przebiegu


def metric_info(key: str) -> Metric:
    """Opis metryki; dla ocen (``zbiór.metryka``) etykieta zawiera nazwę zbioru."""
    if key in RUN_METRICS:
        return RUN_METRICS[key]
    if key in TIME_METRICS:
        return TIME_METRICS[key]
    split, _, name = key.partition(".")
    if name not in EVAL_METRICS:
        raise ValueError(f"Nieznana metryka {key!r}")
    m = EVAL_METRICS[name]
    head, bracket, unit = m.label.partition(" [")
    return Metric(f"{head}, zbiór {SPLIT_LABELS.get(split, split)}{bracket}{unit}", m.scale, m.digits)


def report_section(definition: dict[str, Any]) -> tuple[list[str], list[dict[str, Any]]]:
    """Sprawdzona lista metryk tabeli i lista wykresów."""
    section = definition.get("report") or {}
    unknown = set(section) - {"metrics", "plots", "only_seeds"}
    if unknown:
        raise ValueError(f"Nieznane klucze sekcji report: {sorted(unknown)}")
    metrics, specs = section.get("metrics") or [], section.get("plots") or []
    if not metrics:
        raise ValueError("Definicja bez report.metrics - nie wiadomo, co ma być w tabeli")
    names = []
    for spec in specs:
        kind = spec.get("type")
        if kind not in PLOT_KEYS:
            raise ValueError(f"Nieznany typ wykresu {kind!r}; dostępne: {sorted(PLOT_KEYS)}")
        if set(spec) - PLOT_OPTIONAL.get(kind, set()) != {"type", "name"} | PLOT_KEYS[kind]:
            raise ValueError(f"Wykres {kind}: wymagane pola {sorted({'name'} | PLOT_KEYS[kind])}, "
                             f"podano {sorted(set(spec) - {'type'})}")
        unknown = set(spec.get("variants") or []) - {v["name"] for v in definition["variants"]}
        if unknown:
            raise ValueError(f"Wykres {spec['name']!r}: nieznane warianty {sorted(unknown)}")
        names.append(spec["name"])
        if kind == "bars" and len({_axis_label(m) for m in spec["metrics"]}) != 1:
            raise ValueError("Wykres słupkowy: metryki muszą mieć wspólną skalę")
    if len(set(names)) != len(names):
        raise ValueError(f"Powtórzone nazwy wykresów: {names}")
    for key, rule in (section.get("only_seeds") or {}).items():
        if key not in required_metrics(metrics, specs) or set(rule) != {"seeds", "reason"}:
            raise ValueError(f"only_seeds: {key!r} musi być w raporcie i mieć pola seeds i reason")
        if not rule["seeds"] or not set(rule["seeds"]) <= set(definition["seeds"]):
            raise ValueError(f"only_seeds: ziarna {rule['seeds']} spoza {definition['seeds']}")
    known = {eval_name(split, file) for split, file in eval_sets(definition)}
    for spec in specs:
        if spec["type"] == "confusion" and (spec["of"] not in CONFUSION or spec["split"] not in known):
            raise ValueError(f"Wykres {spec['name']!r}: of to rank albo suit, a split musi być "
                             "w polu evaluate")
    for key in required_metrics(metrics, specs):
        metric_info(key)
        split = key.partition(".")[0]
        if key not in RUN_METRICS and key not in TIME_METRICS and split not in known:
            raise ValueError(f"Metryka {key!r}: zbioru {split!r} nie ma w polu evaluate")
    return metrics, specs


def required_metrics(metrics: list[str], specs: list[dict[str, Any]]) -> list[str]:
    keys = list(metrics)
    for spec in specs:
        if spec["type"] == "confusion":
            continue   # liczona z zapisanych predykcji, nie z metryk
        for name in PLOT_KEYS[spec["type"]]:
            keys += spec[name] if isinstance(spec[name], list) else [spec[name]]
    return list(dict.fromkeys(keys))


@dataclass
class Collected:
    runs: pd.DataFrame                # wiersz na przebieg, kolumny = klucze metryk
    logs: dict[str, list[pd.DataFrame]]
    sources: list[dict[str, Any]]
    missing: list[str] = field(default_factory=list)
    predictions: dict[tuple[str, str], list[pd.DataFrame]] = field(default_factory=dict)


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def convergence_epoch(log: pd.DataFrame) -> int:
    """Pierwsza epoka z dokładnością walidacyjną najwyżej o 1 pp niższą od maksimum przebiegu."""
    reached = log["val_acc"] >= log["val_acc"].max() - CONVERGENCE_MARGIN
    return int(log.loc[reached, "epoch"].iloc[0])


def _times(run_dir: Path, variant: str, experiment: str, measured: dict[str, Any]
           ) -> dict[str, Any]:
    """Czasy z pomiaru eksperymentu, a w starszych eksperymentach z katalogu przebiegu."""
    if measured:
        entry = dict(measured.get(variant) or {})
        return entry if entry.pop("run", None) == run_dir.name else {}
    if not run_dir.name[11:].startswith(f"{_slug(experiment)}_"):
        return {}   # czas z cudzego pomiaru nie nadaje się do porównania
    return _read_json(run_dir / "metrics" / "inference_time.json")


def collect(definition: dict[str, Any], keys: list[str], root: Path | None = None) -> Collected:
    """Metryki wszystkich zaplanowanych przebiegów i lista braków."""
    sources_from = [definition["experiment"], *(definition.get("reuse") or [])]
    labels = {v["name"]: v.get("label", v["name"]) for v in definition["variants"]}
    rows, logs, sources, missing = [], {}, [], []
    timed: set[tuple[str, str]] = set()
    experiment = definition["experiment"]
    base = Path(root) if root is not None else REPO_ROOT / "experiments"
    measured = _read_json(base / experiment / "inference_time.json")
    splits = {s["split"] for s in (definition.get("report") or {}).get("plots") or []
              if s.get("type") == "confusion"}
    predictions: dict[tuple[str, str], list[pd.DataFrame]] = {}
    runs = [run for run in plan_runs(definition) if not run.part]
    for run in runs:
        config = expand_config(run.config)
        run_dir = find_completed(config, sources_from, root)
        if run_dir is None:
            missing.append(f"{run.variant} s{run.seed}: brak ukończonego przebiegu")
            continue
        row: dict[str, Any] = {"variant": run.variant, "label": labels[run.variant],
                               "seed": run.seed, "run": run_dir.name}
        summary = _read_json(run_dir / "metrics" / "summary.json")
        size = (config.get("input") or {}).get("size", (160, 224))
        values = {**summary, "input_height": size[1]}
        log_file = run_dir / "metrics" / "training_log.csv"
        if run.pair is None:   # para nie ma własnego treningu
            log = pd.read_csv(log_file)
            logs.setdefault(run.variant, []).append(log)
            values["convergence_epoch"] = convergence_epoch(log)
        row.update({k: values[k] for k in RUN_METRICS if k in values})
        for split, file in eval_sets(definition):
            name = eval_name(split, file)
            result = load_eval(run_dir, name, file) or {}
            if {"rank_accuracy", "suit_accuracy"} <= set(result):
                result["rank_suit_product"] = result["rank_accuracy"] * result["suit_accuracy"]
            row.update({f"{name}.{k}": result[k] for k in EVAL_METRICS if k in result})
        for split in sorted(splits):
            file = run_dir / "metrics" / f"predictions_{split}.csv"
            if file.is_file():
                predictions.setdefault((run.variant, split), []).append(pd.read_csv(file))
            else:
                missing.append(f"{run.variant} s{run.seed}: brak predykcji {split}")
        for device, t in _times(run_dir, run.variant, experiment, measured).items():
            row[f"time.{device}"] = t["median_ms"]
            if t.get("peak_memory_mb") is not None:
                row[f"memory.{device}"] = t["peak_memory_mb"]
        timed |= {(run.variant, k) for k in TIME_METRICS if k in row}

        missing += [f"{run.variant} s{run.seed}: brak {k}" for k in keys
                    if k not in row and k not in TIME_METRICS]
        rows.append(row)
        git = _read_json(run_dir / "environment.json").get("git") or {}
        sources.append({"variant": run.variant, "seed": run.seed, "run": run_dir.name,
                        "commit": git.get("commit"), "dirty": git.get("dirty")})
    # czas nie zależy od wartości wag, więc wystarcza pomiar jednego przebiegu wariantu
    missing += [f"{v}: brak pomiaru {k}" for v in dict.fromkeys(r.variant for r in runs) for k in keys
                if k in TIME_METRICS and (v, k) not in timed]
    return Collected(pd.DataFrame(rows), logs, sources, missing, predictions)


def aggregate(runs: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Średnia, odchylenie z próby (n - 1) i liczba wartości; kolejność wariantów z definicji."""
    out = []
    for variant, group in runs.groupby("variant", sort=False):
        row = {"variant": variant, "label": group["label"].iloc[0], "seeds": len(group)}
        for key in keys:
            values = (group[key].dropna() if key in group else pd.Series(dtype=float)).astype(float)
            row[f"{key}.mean"] = values.mean()
            row[f"{key}.std"] = values.std(ddof=1)
            row[f"{key}.n"] = len(values)
        out.append(row)
    return pd.DataFrame(out)


def format_cell(mean: float, std: float, metric: Metric) -> str:
    if math.isnan(mean):
        return "—"
    text = plots.decimal_comma(mean * metric.scale, metric.digits)
    if math.isnan(std) or metric.constant:
        return text
    return f"{text} ± {plots.decimal_comma(std * metric.scale, metric.digits)}"


def markdown_table(table: pd.DataFrame, metrics: list[str]) -> str:
    header = ["Wariant", "Ziarna", *(metric_info(k).label for k in metrics)]
    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    for _, row in table.iterrows():
        cells = [row["label"], str(row["seeds"])]
        cells += [format_cell(row[f"{k}.mean"], row[f"{k}.std"], metric_info(k)) for k in metrics]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _scaled(table: pd.DataFrame, key: str, what: str) -> list[float]:
    return [float(v) * metric_info(key).scale for v in table[f"{key}.{what}"]]


def _axis_label(key: str) -> str:
    split, _, name = key.partition(".")
    return EVAL_METRICS[name].label if name in EVAL_METRICS else metric_info(key).label


def draw(spec: dict[str, Any], table: pd.DataFrame, logs: dict[str, list[pd.DataFrame]],
         path: Path, predictions: dict[tuple[str, str], list[pd.DataFrame]] | None = None
         ) -> list[Path]:
    kind = spec["type"]
    if kind == "confusion":
        count, labels = CONFUSION[spec["of"]]
        panels = []
        for _, r in table.iterrows():
            found = (predictions or {}).get((r["variant"], spec["split"]))
            if found and r["variant"] in (spec.get("variants") or [r["variant"]]):
                cards = pd.concat(found)
                panels.append({"label": r["label"], "cm": count(
                    [card_to_index(c) for c in cards["true"]],
                    [card_to_index(c) for c in cards["pred"]])})
        return plots.confusion(panels, labels, path) if panels else []
    if kind == "curves":
        series = [{"label": r["label"], "logs": [log.assign(val_acc=log["val_acc"] * 100)
                                                 for log in logs[r["variant"]]]}
                  for _, r in table.iterrows()
                  if r["variant"] in (spec.get("variants") or logs)]
        if not series:
            return []
        return plots.curves(series, [("val_loss", "Strata walidacyjna"),
                                     ("val_acc", "Dokładność walidacyjna [%]")], path)

    # w raporcie częściowym wariant bez którejś z miar wypada z wykresu
    keys = required_metrics([], [spec])
    table = table.dropna(subset=[f"{k}.mean" for k in keys])
    if table.empty:
        return []
    if kind == "bars":
        series = [{"label": f"zbiór {SPLIT_LABELS.get(k.partition('.')[0], k)}",
                   "mean": _scaled(table, k, "mean"), "std": _scaled(table, k, "std")}
                  for k in spec["metrics"]]
        return plots.bars(list(table["label"]), series, _axis_label(spec["metrics"][0]), path,
                          metric_info(spec["metrics"][0]).digits)
    if kind == "scatter":
        columns = zip(table["label"], *(_scaled(table, spec[a], w) for a in "xy"
                                        for w in ("mean", "std")), strict=True)
        points = [{"label": label, "x": x, "x_std": xs, "y": y, "y_std": ys}
                  for label, x, xs, y, ys in columns]
        return plots.scatter(points, metric_info(spec["x"]).label, metric_info(spec["y"]).label, path)
    sides = [{"label": metric_info(spec[s]).label, "mean": _scaled(table, spec[s], "mean"),
              "std": _scaled(table, spec[s], "std")} for s in ("left", "right")]
    return plots.dual_axis(_scaled(table, spec["x"], "mean"), metric_info(spec["x"]).label,
                           *sides, path)


def write_report(definition: dict[str, Any], collected: Collected, out_dir: Path) -> list[Path]:
    """Tabela (Markdown, CSV), wykresy i plik źródeł przy każdym z nich."""
    metrics, specs = report_section(definition)
    partial = bool(collected.missing)
    suffix = "_czesciowy" if partial else ""
    only_seeds = definition["report"].get("only_seeds") or {}
    runs = collected.runs.copy()
    for key, rule in only_seeds.items():
        if key in runs:
            runs[key] = runs[key].where(runs["seed"].isin(rule["seeds"]))
    table = aggregate(runs, required_metrics(metrics, specs))
    git = _git_info(REPO_ROOT, REPO_ROOT / "experiments")
    sources = {"experiment": definition["experiment"], "partial": partial,
               "missing": collected.missing, "report_commit": git["commit"],
               "report_dirty": git["dirty"], "only_seeds": only_seeds,
               "runs": collected.sources}
    written = []

    def save_sources(folder: Path, name: str) -> None:
        path = folder / f"{name}.sources.json"
        path.write_text(json.dumps(sources, indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(path)

    tables = Path(out_dir) / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    name = f"wyniki{suffix}"
    text = markdown_table(table, metrics)
    if (table["seeds"] > 1).any():
        text += "\nŚrednia ± odchylenie standardowe z próby (n − 1) po ziarnach.\n"
    for key, rule in only_seeds.items():
        text += (f"\n{metric_info(key).label}: tylko ziarna {', '.join(map(str, rule['seeds']))} - "
                 f"{rule['reason']}.\n")
    if partial:
        text = "**Raport częściowy** - brakuje:\n\n" + "".join(
            f"- {m}\n" for m in collected.missing) + "\n" + text
    (tables / f"{name}.md").write_text(text, encoding="utf-8")
    # w CSV wartości bez zaokrągleń i przeliczeń
    table.to_csv(tables / f"{name}.csv", index=False)
    written += [tables / f"{name}.md", tables / f"{name}.csv"]
    save_sources(tables, name)

    for spec in specs:
        name = f"{spec['name']}{suffix}"
        files = draw(spec, table, collected.logs, Path(out_dir) / "plots" / name,
                     collected.predictions)
        if files:
            written += files
            save_sources(Path(out_dir) / "plots", name)
    return written
