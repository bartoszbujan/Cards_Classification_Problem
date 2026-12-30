"""E5: rozpoznawanie własnych kart z korekcją perspektywy i bez niej (F10-T2).

Warianty: P - model z E1 na wyprostowanych wycinkach, B - model uczony na wycinkach z ramki,
P_crop - model z E1 na wycinkach z ramki. Części wykonywane osobno:

    python scripts/evaluate_rectification.py cards      # ręczne narożniki i ramki
    python scripts/evaluate_rectification.py pipeline   # cały potok, bez progu pewności
    python scripts/evaluate_rectification.py time       # na nieobciążonym komputerze
    python scripts/evaluate_rectification.py report     # tabele i wykres z zapisanych wyników
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cardvision.classification.base import TorchCardClassifier
from cardvision.classification.dataset import load_split
from cardvision.classification.train import expand_config
from cardvision.config import DETECTORS, load_config
from cardvision.datasets.annotations import bounding_box, read_annotations
from cardvision.evaluation import plots
from cardvision.evaluation.metrics_e2e import CORRECT, MISSED, card_outcome
from cardvision.evaluation.pipeline_eval import load_annotated, match_cards
from cardvision.evaluation.rectification import (ANGLE_LABELS, VARIANTS, accuracy_table, angle_bin,
                                                 decide, with_total)
from cardvision.geometry.rectify import crop_card, rectify
from cardvision.io.image_source import read_image
from cardvision.labels import index_to_card
from cardvision.pipeline.card_pipeline import CardPipeline
from cardvision.utils.experiment import REPO_ROOT
from cardvision.utils.grid import find_completed, load_definition, plan_runs

DEFINITION = REPO_ROOT / "configs" / "experiments" / "e05_rectification.yaml"
CROPS = REPO_ROOT / "data" / "splits" / "own_crops_v2.json"
SCENES = REPO_ROOT / "data" / "splits" / "own_scenes_v2.json"
METADATA = REPO_ROOT / "data" / "metadata"
OUT = REPO_ROOT / "experiments" / "e05"
TUNE, TEST = ("tune", "tune_angle"), ("test", "test_angle")


def trained_runs() -> dict[tuple[str, int], Path]:
    definition = load_definition(DEFINITION)
    sources = [definition["experiment"], *definition["reuse"]]
    runs = {(r.variant, r.seed): find_completed(expand_config(r.config), sources)
            for r in plan_runs(definition)}
    if None in runs.values():
        raise SystemExit(f"Brak przebiegów: {[k for k, v in runs.items() if v is None]}")
    return runs


def card_info() -> pd.DataFrame:
    info = pd.read_csv(METADATA / "crops.csv")
    info["covered"] = info["visible"] < 1
    info["angle"] = angle_bin(info["view_angle"])
    return info[["file", "photo", "session_id", "card", "covered", "view_angle", "angle"]]


def evaluate_cards(runs: dict, system) -> None:
    annotations = read_annotations(METADATA / "annotations.csv")
    info = card_info().set_index("file")
    entries = []
    for split in (*TUNE, *TEST):
        for part in (split, f"{split}_covered"):
            root, files = load_split(CROPS, part)
            entries += [{"split": split, "file": e["file"], "root": root} for e in files]
    images: dict[str, np.ndarray] = {}
    straight, boxes = [], []
    for e in entries:
        row = info.loc[e["file"]]
        if row["photo"] not in images:
            images = {row["photo"]: read_image(REPO_ROOT / "data" / "own" / "images" / row["photo"])}
        image = images[row["photo"]]
        card = next(a for a in annotations[row["photo"]] if a.card == row["card"])
        straight.append(read_image(e["root"] / e["file"]))
        boxes.append(crop_card(image, bounding_box(card, image.shape[1], image.shape[0]),
                               system.pipeline.rectify))
    base = pd.DataFrame([{"split": e["split"], "file": e["file"], **info.loc[e["file"]]} for e in entries])
    base = base.drop(columns="photo").rename(columns={"card": "true"})

    parts = []
    for variant, (model, rectified) in VARIANTS.items():
        for (name, seed), run_dir in runs.items():
            if name != model:
                continue
            classifier = TorchCardClassifier(run_dir / "weights" / "best.pt")
            source = straight if rectified else boxes
            probs = np.vstack([classifier.predict(source[i:i + 64]) for i in range(0, len(source), 64)])
            parts.append(base.assign(variant=variant, seed=seed,
                                     pred=[index_to_card(int(i)) for i in probs.argmax(1)],
                                     confidence=probs.max(1).round(4)))
    pd.concat(parts).to_csv(OUT / "cards.csv", index=False)


def evaluate_pipeline(runs: dict, system) -> None:
    detector = DETECTORS[system.detector][1](system.detector_config)
    pipelines = {(variant, seed): CardPipeline(
                    detector, TorchCardClassifier(run_dir / "weights" / "best.pt"),
                    replace(system.pipeline, rectify_enabled=rectified, decision=None))
                 for variant, (model, rectified) in VARIANTS.items()
                 for (name, seed), run_dir in runs.items() if name == model}
    rows = []
    for split in (*TUNE, *TEST):
        for sample in load_annotated(SCENES, split):
            image = read_image(sample.path)
            gt = sample.boxes_xyxy(image.shape[1], image.shape[0])
            for (variant, seed), pipeline in pipelines.items():
                result = pipeline.process(image, sample.path.name)
                rows += [{"split": split, "variant": variant, "seed": seed, **row}
                         for row in match_cards(result, gt, sample.cards)]
    table = pd.DataFrame(rows).drop(columns=["status", "score"])
    info = card_info().rename(columns={"photo": "file", "card": "true", "file": "crop"})
    table = table.merge(info.drop(columns="crop"), on=["file", "true"], how="left")
    if table.loc[table["true"].notna(), "angle"].isna().any():
        raise ValueError("Karty z wyników nie ma na liście wycinków")
    table.to_csv(OUT / "pipeline_cards.csv", index=False)


def measure_time(runs: dict, system, repeats: int) -> None:
    """Czas na jedną kartę; etapy na zmianę, żeby chwilowe obciążenie nie trafiło w jeden wariant."""
    detector = DETECTORS[system.detector][1](system.detector_config)
    cfg = system.pipeline
    samples = [s for split in TUNE for s in load_annotated(SCENES, split)]
    cards = []
    for sample in samples:
        image = read_image(sample.path)
        cards += [(image, d) for d in detector.detect(image)[:4]]
    straight = [rectify(im, d, cfg.rectify, cfg.corners).image for im, d in cards]
    boxes = [crop_card(im, d.bbox, cfg.rectify) for im, d in cards]

    steps = {"prostowanie": lambda i: rectify(*cards[i], cfg.rectify, cfg.corners),
             "wycinek z ramki": lambda i: crop_card(cards[i][0], cards[i][1].bbox, cfg.rectify)}
    for device in ("cuda", "cpu") if torch.cuda.is_available() else ("cpu",):
        for variant, crops in (("P", straight), ("B", boxes)):
            run_dir = next(d for (name, _), d in runs.items() if name == VARIANTS[variant][0])
            model = TorchCardClassifier(run_dir / "weights" / "best.pt", device)
            steps[f"klasyfikacja {variant} {device}"] = lambda i, m=model, c=crops: m.predict([c[i]])
    times: dict[str, list[float]] = {name: [] for name in steps}
    for name, step in steps.items():
        for i in range(min(20, len(cards))):
            step(i)
    for _ in range(repeats):
        for name, step in steps.items():
            # po etapie na CPU karta graficzna ma obniżone taktowanie i pierwsze wywołania są wolniejsze
            for i in range(min(20, len(cards))):
                step(i)
            for i in range(len(cards)):
                start = time.perf_counter()
                step(i)
                times[name].append((time.perf_counter() - start) * 1000)
    result = {"cards": len(cards), "repeats": repeats, "cpu": platform.processor(),
              "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
              "measured": datetime.now().isoformat(timespec="seconds"),
              "ms_per_card": {k: {"median": float(np.median(t)), "p95": float(np.percentile(t, 95))}
                              for k, t in times.items()}}
    (OUT / "time.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["ms_per_card"], indent=2, ensure_ascii=False))


def report() -> None:
    cards = pd.read_csv(OUT / "cards.csv")
    cards["correct"] = cards["true"] == cards["pred"]
    cards["variant"] = pd.Categorical(cards["variant"], list(VARIANTS))
    cards = cards.sort_values(["variant", "view_angle"], kind="stable").astype({"variant": str})
    whole = cards[~cards["covered"]]
    decision = decide(whole[whole["split"].isin(TUNE)])
    (OUT / "decision.json").write_text(json.dumps(decision, indent=2, ensure_ascii=False), encoding="utf-8")
    tables = OUT / "tables"
    tables.mkdir(exist_ok=True)
    whole = whole.assign(group=np.where(whole["split"].isin(TUNE), "tune", "test"))
    by_angle = accuracy_table(with_total(whole, "angle"), ["group", "angle"])
    by_angle.to_csv(tables / "kat.csv", index=False)
    accuracy_table(whole, ["split"]).to_csv(tables / "zbiory.csv", index=False)
    accuracy_table(whole, ["group", "session_id"]).to_csv(tables / "sesje.csv", index=False)
    covered = accuracy_table(cards[cards["covered"]], ["split"])
    covered.to_csv(tables / "zasloniete.csv", index=False)

    test = by_angle[by_angle["group"] == "test"].set_index(["variant", "angle"])
    series = [{"label": label, "mean": [100 * test.loc[(v, a), "mean"] for a in ANGLE_LABELS],
               "std": [100 * test.loc[(v, a), "std"] for a in ANGLE_LABELS]}
              for v, label in (("P", "z korekcją"), ("B", "bez korekcji"),
                               ("P_crop", "korekcja tylko w treningu"))]
    groups = [f"{a}, n = {test.loc[('P', a), 'n']}" for a in ANGLE_LABELS]
    plots.bars(groups, series, "dokładność na własnych kartach [%]", OUT / "plots" / "dokladnosc_kat")

    rows = pd.read_csv(OUT / "pipeline_cards.csv").astype(object)
    rows = rows.where(rows.notna(), None)
    real, false = rows[rows["true"].notna()], rows[rows["true"].isna()]
    real = real.assign(outcome=[card_outcome({**r, "status": None}) for r in real.to_dict("records")])
    real["covered"] = real["covered"].astype(bool)
    real["correct"] = real["outcome"] == CORRECT
    e2e = accuracy_table(real, ["split", "covered"])
    extra = real.groupby(["split", "covered", "variant"]).agg(
        missed=("outcome", lambda o: (o == MISSED).mean()),
        rectified=("rectified", lambda r: r.eq(True).sum() / r.notna().sum())).reset_index()
    e2e = e2e.merge(extra, on=["split", "covered", "variant"])
    # fałszywa detekcja nie należy do żadnej karty, więc jest podana tylko przy całych
    e2e["false_per_seed"] = [
        None if c else ((false["split"] == s) & (false["variant"] == v)).sum() / real["seed"].nunique()
        for s, c, v in zip(e2e["split"], e2e["covered"], e2e["variant"])]
    e2e.to_csv(tables / "potok.csv", index=False)

    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.max_rows", 200):
        print(json.dumps(decision, indent=2, ensure_ascii=False))
        for table in (by_angle, accuracy_table(whole, ["split"]), covered, e2e):
            print(table.round(3).to_string(index=False), "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("cards", "pipeline", "time", "report"))
    parser.add_argument("--repeats", type=int, default=5, help="powtórzenia pomiaru czasu")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.part == "report":
        report()
        return 0
    runs, system = trained_runs(), load_config("configs/pipeline/default.yaml")
    if args.part == "cards":
        evaluate_cards(runs, system)
    elif args.part == "pipeline":
        evaluate_pipeline(runs, system)
    else:
        measure_time(runs, system, args.repeats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
