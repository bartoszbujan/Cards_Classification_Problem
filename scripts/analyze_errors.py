"""Analiza błędów klasyfikacji z zapisanych predykcji E3 (F9-T9).

Zapisuje tabele, podsumowanie i macierz 52x52 w ``experiments/f9-t9_errors/``. Kategorie
obrazów błędnych we wszystkich ziarnach są przypisywane ręcznie w ``categories.csv``; gdy plik
istnieje, powstaje też plansza z przykładami oznaczonymi w kolumnie ``example``. Plansza zostaje
w ``results/`` (poza repozytorium), bo pochodzenie części zdjęć ze zbioru jest niepewne.

    python scripts/analyze_errors.py
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from cardvision.classification.dataset import load_split
from cardvision.evaluation import error_analysis as ea
from cardvision.evaluation import plots
from cardvision.evaluation.confusion import CARD_LABELS, card_confusion
from cardvision.io.image_source import read_image
from cardvision.labels import card_display, card_to_index
from cardvision.preprocessing.basic import bgr_to_rgb
from cardvision.utils.experiment import REPO_ROOT

EXPERIMENTS = REPO_ROOT / "experiments"
SPLIT_FILE = REPO_ROOT / "data" / "splits" / "classification_v1.json"
MODELS = {"cards52": "A", "pair": "B", "multihead": "C"}   # nazwy wariantów jak w opisie E3
SETS = ("val", "test")
# hipotezy z sekcji 10.4 planu
HYPOTHESES = {"6 9": "rank", "K Q": "rank", "C S": "suit", "D H": "suit"}
FIGURES = REPO_ROOT / "results" / "thesis_figures"
CROPS = REPO_ROOT / "data" / "metadata" / "crops.csv"
CONDITIONS = ("view_angle", "brightness", "sharpness")
OWN_SETS = ("own_test", "own_test_angle", "own_test_covered")
TILES = 4   # obrazów w wierszu planszy


def load_runs() -> tuple[dict[str, dict[str, list[pd.DataFrame]]], list[str]]:
    """Predykcje według wariantu i zbioru, ziarna w kolejności rosnącej."""
    sources = json.loads((EXPERIMENTS / "e03" / "tables" / "wyniki.sources.json")
                         .read_text(encoding="utf-8"))["runs"]
    sources = sorted((s for s in sources if s["variant"] in MODELS), key=lambda s: s["seed"])
    out: dict[str, dict[str, list[pd.DataFrame]]] = {m: {} for m in MODELS.values()}
    for s in sources:
        for split in SETS:
            path = EXPERIMENTS / s["run"] / "metrics" / f"predictions_{split}.csv"
            out[MODELS[s["variant"]]].setdefault(split, []).append(pd.read_csv(path))
    return out, [s["run"] for s in sources]


def draw_matrix(runs: list[pd.DataFrame], path: Path) -> None:
    cards = pd.concat(runs)
    cm = card_confusion([card_to_index(c) for c in cards["true"]],
                        [card_to_index(c) for c in cards["pred"]])
    plots.confusion_map(cm, CARD_LABELS, path)


def draw_examples(categories: pd.DataFrame, images: pd.DataFrame, path: Path) -> None:
    root, _ = load_split(SPLIT_FILE, "val")
    chosen = categories[categories["example"] == 1].merge(images, on="file")
    tiles = []
    for _, r in chosen.iterrows():
        preds = " / ".join(dict.fromkeys(card_display(c) for c in r["preds"].split()))
        tiles.append((bgr_to_rgb(read_image(root / r["file"])),
                      f"{card_display(r['true'])} → {preds}", r["category"]))
    plots.image_grid(tiles, path, TILES)


def own_conditions(run_names: list[str]) -> tuple[pd.DataFrame, dict[str, dict]]:
    """Własne wycinki ze średnią z ziaren i warunkami zdjęcia oraz korelacje rang."""
    crops = pd.read_csv(CROPS)[["file", "session_id", "visible", *CONDITIONS]]
    tables, summary = [], {}
    for name in OWN_SETS:
        runs = pd.concat(pd.read_csv(EXPERIMENTS / run / "metrics" / f"predictions_{name}.csv")
                         for run in run_names)
        table = (runs.assign(wrong=runs["true"] != runs["pred"]).groupby("file", sort=False)
                 .agg(true=("true", "first"), wrong=("wrong", "sum"), p_true=("p_true", "mean"))
                 .reset_index().merge(crops, on="file", validate="one_to_one"))
        tables.append(table.assign(split=name))
        summary[name] = {
            "images": len(table), "errors": int(table["wrong"].sum()),
            "predictions": len(runs), "min_p_true": round(float(table["p_true"].min()), 4),
            "corr_p_true": {c: ea.rank_correlation(table["p_true"], table[c])
                            for c in CONDITIONS}}
    return pd.concat(tables), summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=EXPERIMENTS / "f9-t9_errors")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    data, sources = load_runs()
    train_counts = Counter(e["label"] for e in load_split(SPLIT_FILE, "train")[1])
    kinds, pairs, images, classes = [], [], [], []
    summary: dict[str, dict] = {}
    for model, splits in data.items():
        by_split = {}
        for split, runs in splits.items():
            key = {"model": model, "split": split}
            kinds.append({**key, **ea.error_kinds(runs)})
            tables = {level: ea.confused_pairs(runs, level) for level in ("rank", "suit", "card")}
            pairs += [t.assign(**key, level=level) for level, t in tables.items()]
            wrong = ea.image_errors(runs)
            images.append(wrong.assign(**key))
            by_split[split] = per_class = ea.class_errors(runs, train_counts)
            classes.append(per_class.assign(**key))
            summary[f"{model}_{split}"] = {
                "wrong_in_seeds": {str(n): int((wrong["wrong"] == n).sum())
                                   for n in range(1, len(runs) + 1)},
                "hypotheses": {pair: int(tables[level].set_index("pair")["errors"].get(pair, 0))
                               for pair, level in HYPOTHESES.items()},
                "corr_error_vs_train_images": ea.rank_correlation(per_class["error_rate"],
                                                                  per_class["train_images"])}
        summary[f"{model}_val_test"] = {"corr_class_error": ea.rank_correlation(
            by_split["val"]["error_rate"], by_split["test"]["error_rate"])}

    reference = [s for s in sources if "_e01_" in s]
    own, summary["own_conditions"] = own_conditions(reference)
    own[["split", *own.columns.drop("split")]].round(4).to_csv(
        args.out / "own_conditions.csv", index=False)

    # ile obrazów stale błędnych w A pozostaje stale błędnych w B i C
    all_images = pd.concat(images)
    always = {k: set(g.loc[g["wrong"] == len(data["A"]["val"]), "file"])
              for k, g in all_images.groupby(["model", "split"])}
    for split in SETS:
        base = always["A", split]
        summary[f"always_wrong_{split}"] = {
            "A": len(base), "also_in_B": len(base & always["B", split]),
            "also_in_C": len(base & always["C", split]),
            "also_in_B_and_C": len(base & always["B", split] & always["C", split])}

    pd.DataFrame(kinds).to_csv(args.out / "kinds.csv", index=False)
    for name, frames in (("pairs", pairs), ("images", images), ("classes", classes)):
        table = pd.concat(frames)
        first = [c for c in ("model", "split", "level") if c in table]
        table[first + [c for c in table if c not in first]].round(4).to_csv(
            args.out / f"{name}.csv", index=False)
    (args.out / "summary.json").write_text(
        json.dumps({"runs": sources, **summary}, indent=2, ensure_ascii=False), encoding="utf-8")
    draw_matrix(data["A"]["val"], args.out / "plots" / "pomylki_karty_a")

    manual = args.out / "categories.csv"
    if manual.is_file():
        val = all_images[(all_images["model"] == "A") & (all_images["split"] == "val")]
        categories = pd.read_csv(manual)
        if set(categories["file"]) != always["A", "val"]:
            raise SystemExit("categories.csv nie obejmuje dokładnie obrazów stale błędnych w A na val")
        print(categories["category"].value_counts().to_string())
        draw_examples(categories, val, FIGURES / "f9-t9_przyklady_bledow")
    print(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
