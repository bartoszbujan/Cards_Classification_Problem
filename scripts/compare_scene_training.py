"""E6b: czy o wyniku E6 zadecydowały dane treningowe klasyfikatora (F10-T5b).

Trzy systemy: obecny dwuetapowy, dwuetapowy z klasyfikatorem uczonym także na kartach ze scen
i jednoetapowy. Próg każdego z nich pochodzi z tune i tej samej reguły.

    python scripts/compare_scene_training.py tune      # temperatura i progi
    python scripts/compare_scene_training.py evaluate  # jeden przebieg na zbiorach testowych
    python scripts/compare_scene_training.py report
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import yaml
from compare_architectures import (PUBLIC, one_stage, records, select_threshold, system_rows,
                                   train_seconds)

from cardvision.classification.calibration import apply_temperature, calibration_report, fit_temperature
from cardvision.classification.evaluate import score_split
from cardvision.config import build_pipeline, load_config
from cardvision.evaluation import plots
from cardvision.evaluation.metrics_e2e import card_outcome, e2e_summary
from cardvision.evaluation.pipeline_eval import load_annotated
from cardvision.evaluation.single_stage import data_explain_gap, paired_comparison
from cardvision.utils.experiment import REPO_ROOT

SCENES = REPO_ROOT / "data" / "splits" / "own_scenes_v3.json"
CARDS = REPO_ROOT / "data" / "splits" / "classification_v1.json"
OUT = REPO_ROOT / "experiments" / "e06b"
RUN = "2026-12-31_e06b_resnet18-scenes_s42"
LABELS = {"current": "dwuetapowy", "retrained": "dwuetapowy, douczony", "one_stage": "jednoetapowy"}
GROUPS = {"s17_covered": "S17, zasłonięte", "s17_whole": "S17, całe", "own_covered": "S11, zasłonięte",
          "own_whole": "własne, całe", "own": "własne bez S17", "public": "zbiór publiczny"}
PAIRS = (("retrained", "current"), ("one_stage", "retrained"), ("one_stage", "current"))
MAX_WHOLE_LOSS = 0.01   # największa strata na całych kartach, przy której douczony jest kandydatem do F10-T10


def make_systems(temperature: float) -> dict:
    config = load_config("configs/pipeline/default.yaml")
    retrained = replace(config, classifier_weights=f"experiments/{RUN}/weights/best.pt", temperature=temperature)
    return {"current": build_pipeline(config), "retrained": build_pipeline(retrained),
            "one_stage": one_stage(config, None)}


def tune() -> None:
    # publiczny val, jak dla obecnych wag; val z treningu zawiera też wycinki ze scen
    scores, ds = score_split(REPO_ROOT / "experiments" / RUN, "val", split_file=CARDS)
    temperature = round(fit_temperature(scores, ds.labels), 4)
    raw = calibration_report(scores, ds.labels, 10)
    scaled = calibration_report(apply_temperature(scores, temperature), ds.labels, 10)

    target = yaml.safe_load((REPO_ROOT / "configs" / "experiments" / "threshold.yaml")
                            .read_text(encoding="utf-8"))["target_accuracy"]
    samples = [s for split in ("tune", "tune_angle") for s in load_annotated(SCENES, split)]
    rows = pd.DataFrame(system_rows(make_systems(temperature), "tune", samples))
    lowest = {"current": 0.0, "retrained": 0.0, "one_stage": 0.25}   # YOLO nie zwraca kart poniżej 0,25
    thresholds = {n: select_threshold(rows[rows["system"] == n], lowest[n], target) for n in LABELS}
    OUT.mkdir(parents=True, exist_ok=True)
    rows.to_csv(OUT / "tune_cards.csv", index=False)
    (OUT / "thresholds.json").write_text(json.dumps(
        {"temperature": temperature, "public_val": {"accuracy": raw["accuracy"], "ece_raw": raw["ece"],
                                                    "ece": scaled["ece"]},
         "target_accuracy": target, "systems": thresholds}, indent=2), encoding="utf-8")
    print((OUT / "thresholds.json").read_text(encoding="utf-8"))


def evaluate() -> None:
    path = OUT / "cards.csv"
    if path.exists():
        raise SystemExit(f"{path} już istnieje; zbiory testowe są mierzone raz")
    tuned = json.loads((OUT / "thresholds.json").read_text(encoding="utf-8"))
    systems = make_systems(tuned["temperature"])
    own = [s for split in ("test", "test_angle") for s in load_annotated(SCENES, split)]
    rows = pd.DataFrame(system_rows(systems, "own", own)
                        + system_rows(systems, "s17", load_annotated(SCENES, "test_overlap"))
                        + system_rows(systems, "public", load_annotated(PUBLIC, "test")))
    crops = pd.read_csv(REPO_ROOT / "data" / "metadata" / "crops.csv")
    covered = {(r.photo, r.card): r.visible < 1 for r in crops.itertuples()}
    rows["covered"] = [covered.get((f, c), False) for f, c in zip(rows["file"], rows["true"])]
    rows.to_csv(path, index=False)


def with_status(rows: pd.DataFrame, limits: dict[str, float] | None) -> pd.DataFrame:
    """Status według progów; None - każda znaleziona karta przyjęta."""
    if limits is None:
        status = np.full(len(rows), "nieoceniona", object)
    else:
        status = np.where(rows["score"] >= rows["system"].map(limits), "pewna", "niepewna").astype(object)
    status[rows["pred"].isna()] = None
    return rows.assign(status=status)


def report() -> None:
    rows = pd.read_csv(OUT / "cards.csv")
    tuned = json.loads((OUT / "thresholds.json").read_text(encoding="utf-8"))["systems"]
    limits = {n: t["chosen"]["threshold"] for n, t in tuned.items()}
    own, s17 = rows["dataset"] == "own", rows["dataset"] == "s17"
    masks = {"s17_covered": s17 & rows["covered"], "s17_whole": s17 & ~rows["covered"],
             "own_covered": own & rows["covered"], "own_whole": own & ~rows["covered"], "own": own,
             "public": rows["dataset"] == "public"}

    summary, pairs = [], []
    for mode, data in (("threshold", with_status(rows, limits)), ("all", with_status(rows, None))):
        for group, mask in masks.items():
            correct = {}
            for name in LABELS:
                cards = records(data[mask & (data["system"] == name)])
                s = e2e_summary(cards)
                low, high = s.pop("accuracy_ci95")
                summary.append({"mode": mode, "group": group, "name": GROUPS[group], "system": name, **s,
                                "ci_low": low, "ci_high": high})
                correct[name] = {(r["file"], r["true"]): card_outcome(r) == "correct" for r in cards if r["true"]}
            for a, b in PAIRS:
                p = paired_comparison(correct[a].values(), (correct[b][k] for k in correct[a]))
                pairs.append({"mode": mode, "group": group, "first": a, "second": b, **p})
    summary, pairs = pd.DataFrame(summary), pd.DataFrame(pairs)
    # fałszywa detekcja nie jest ani cała, ani zasłonięta
    split_groups = summary["group"].str.contains("covered|whole")
    summary.loc[split_groups, ["false", "false_accepted", "false_share"]] = None
    (OUT / "tables").mkdir(exist_ok=True)
    summary.to_csv(OUT / "tables" / "wyniki.csv", index=False)
    pairs.to_csv(OUT / "tables" / "pary.csv", index=False)

    main_mode = summary[summary["mode"] == "threshold"].set_index(["group", "system"])
    accuracy = {g: main_mode.loc[g]["accuracy"].to_dict() for g in GROUPS}
    p = {g: float(pairs[(pairs["mode"] == "threshold") & (pairs["group"] == g) & (pairs["first"] == "retrained")]
                  ["p_value"].iloc[0]) for g in GROUPS}
    whole = {n: main_mode.loc[[("own_whole", n), ("s17_whole", n)], "correct"].sum()
             / main_mode.loc[[("own_whole", n), ("s17_whole", n)], "cards"].sum() for n in LABELS}
    decision = {"thresholds": limits,
                "s17_covered": {**accuracy["s17_covered"], "p_retrained_current": p["s17_covered"]},
                "data_explain_gap": data_explain_gap(accuracy["s17_covered"], p["s17_covered"]),
                "whole": whole, "candidate": bool(whole["current"] - whole["retrained"] <= MAX_WHOLE_LOSS + 1e-9),
                "classifier_train_min": train_seconds([RUN]) / 60}
    (OUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

    shown = ["s17_covered", "own_covered", "own_whole", "public"]
    plots.bars_h([GROUPS[g] for g in shown],
                 [{"label": LABELS[n], "mean": [100 * accuracy[g][n] for g in shown]} for n in LABELS],
                 "dokładność end-to-end [%]", OUT / "plots" / "porownanie", digits=1)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_rows", 100):
        print(summary[["mode", "name", "system", "cards", "accuracy", "ci_low", "ci_high", "correct", "wrong", "rejected",
                       "missed", "false", "false_accepted"]].round(3).to_string(index=False), "\n")
        print(pairs.round(4).to_string(index=False), "\n")
    print(json.dumps(decision, indent=2))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("tune", "evaluate", "report"))
    args = parser.parse_args(argv)
    {"tune": tune, "evaluate": evaluate, "report": report}[args.part]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
