"""E9: kalibracja i próg pewności obecnego i douczonego klasyfikatora (F10-T6).

    python scripts/report_calibration.py select   # temperatura, miara i próg na val
    python scripts/report_calibration.py verify   # jeden pomiar gotowego progu
    python scripts/report_calibration.py report   # tabele i wykresy

Reguły są w configs/experiments/threshold.yaml, te same co w F8. Najniższy sprawdzany próg to 0,50
także wtedy, gdy na val wystarczyłby niższy: val nie zawiera rewersów ani innych przedmiotów.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace

import numpy as np
import pandas as pd
import yaml
from compare_architectures import records
from select_threshold import choose_measure

from cardvision.classification.calibration import (apply_temperature, calibration_report,
                                                   fit_temperature)
from cardvision.classification.evaluate import score_split
from cardvision.classification.selective import (MEASURE_LABELS, MEASURES, area_under_risk_coverage,
                                                 choose_threshold, confidence_score,
                                                 risk_coverage_curve, threshold_stats)
from cardvision.config import build_pipeline, load_config
from cardvision.evaluation import plots
from cardvision.evaluation.metrics_e2e import e2e_summary
from cardvision.io.image_source import read_image
from cardvision.pipeline.card_pipeline import DecisionConfig
from cardvision.utils.experiment import REPO_ROOT

OUT = REPO_ROOT / "experiments" / "e09"
CARDS = REPO_ROOT / "data" / "splits" / "classification_v1.json"
RULES = REPO_ROOT / "configs" / "experiments" / "threshold.yaml"
MODELS = {"current": "2026-12-17_f4-t9_resnet18_s42", "retrained": "2026-12-31_e06b_resnet18-scenes_s42",
          "e01_s42": "2026-12-28_e01_resnet18_s42", "e01_s43": "2026-12-28_e01_resnet18_s43",
          "e01_s44": "2026-12-28_e01_resnet18_s44"}
LABELS = {"current": "obecny", "retrained": "douczony"}
OWN_CROPS = REPO_ROOT / "data" / "splits" / "own_crops_v3.json"
CHECKS = {"publiczny test": (CARDS, "test"), "własne, całe": (OWN_CROPS, "test"),
          "własne, pod kątem": (OWN_CROPS, "test_angle"), "S11, zasłonięte": (OWN_CROPS, "test_covered"),
          "S17, całe": (OWN_CROPS, "test_overlap"), "S17, zasłonięte": (OWN_CROPS, "test_overlap_covered")}
# wyniki systemów z E6b: maksimum softmax jest w kolumnie confidence, margines w score
COLUMNS = {"max": "confidence", "margin": "score"}

SCENARIOS = REPO_ROOT / "data" / "interim" / "own_p5_p8"
BASELINE = REPO_ROOT / "experiments" / "2026-12-23_f8-t8_scenarios" / "results.json"
# zawartość zdjęć w kolejności wykryć; None to rewers, joker albo przedmiot
CONTENT = {
    "IMG_1839.jpg": ("7H", "KD", "AS", "10C"), "IMG_1840.jpg": ("10C", "AS", "7H", "KD"),
    "IMG_1841.jpg": ("AS", "10C", "KD", "7H"), "IMG_1843.jpg": ("5C", "QH", "9D", "2S"),
    "IMG_1844.jpg": ("9D", "QH", "5C", "2S"), "IMG_1845.jpg": ("9D", "2S", "5C", "QH"),
    "IMG_1846.jpg": (None,) * 3, "IMG_1847.jpg": (None,) * 3, "IMG_1848.jpg": ("3H", "JS", None, None),
    "IMG_1849.jpg": (None, "8C", "6D", None), "IMG_1850.jpg": (None,) * 2, "IMG_1852.jpg": (None,),
    "IMG_1853.jpg": ("KH", "4S"), "IMG_1854.jpg": (), "IMG_1855.jpg": (None,) * 4,
    "IMG_1856.jpg": ("AD", "9S", "JH")}


def analyse(scores: np.ndarray, labels, rules: dict, n_bins: int = 10) -> dict:
    """Temperatura, kalibracja, miara i próg dla log-prawdopodobieństw z walidacji."""
    labels = np.asarray(labels)
    temperature = round(fit_temperature(scores, labels), 4)
    scaled = apply_temperature(scores, temperature)
    probs, correct = np.exp(scaled), scaled.argmax(1) == labels
    grid = rules["thresholds"]
    count = round((grid["stop"] - grid["start"]) / grid["step"]) + 1
    thresholds = np.linspace(grid["start"], grid["stop"], count).round(4)
    chosen, curves, aurc = {}, {}, {}
    for measure in MEASURES:
        values = confidence_score(probs, measure)
        chosen[measure] = choose_threshold([threshold_stats(values, correct, t) for t in thresholds],
                                           rules["target_accuracy"])
        curves[measure] = [c.tolist() for c in risk_coverage_curve(values, correct)]
        aurc[measure] = area_under_risk_coverage(values, correct)
    return {"n": len(labels), "temperature": temperature,
            "raw": calibration_report(scores, labels, n_bins),
            "calibrated": calibration_report(scaled, labels, n_bins),
            "selected_measure": choose_measure(chosen, rules["min_coverage_gain"]),
            "chosen": chosen, "aurc": aurc, "curves": curves}


def select() -> None:
    rules = yaml.safe_load(RULES.read_text(encoding="utf-8"))
    result = {}
    for name, run in MODELS.items():
        # jawny plik podziału: val z treningu douczonego zawiera też wycinki ze scen
        scores, ds = score_split(REPO_ROOT / "experiments" / run, "val", split_file=CARDS)
        result[name] = {"run": run, **analyse(scores, ds.labels, rules)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "selection.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(selection_table(result).round(4).to_string(index=False))


def selection_table(result: dict) -> pd.DataFrame:
    rows = []
    for name, r in result.items():
        for measure in MEASURES:
            c = r["chosen"][measure] or {}
            low, high = c.get("selective_accuracy_ci95") or (None, None)
            rows.append({"model": name, "accuracy": r["raw"]["accuracy"], "temperature": r["temperature"],
                         "confidence_raw": r["raw"]["mean_confidence"], "ece_raw": r["raw"]["ece"],
                         "ece": r["calibrated"]["ece"], "nll_raw": r["raw"]["nll"], "nll": r["calibrated"]["nll"],
                         "measure": measure, "selected": measure == r["selected_measure"],
                         "aurc": r["aurc"][measure], "threshold": c.get("threshold"),
                         "coverage": c.get("coverage"), "selective_accuracy": c.get("selective_accuracy"),
                         "ci_low": low, "ci_high": high, "accepted_errors": c.get("accepted_errors"),
                         "rejected_correct": c.get("rejected_correct")})
    return pd.DataFrame(rows)


def read_selection() -> dict:
    data = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    for r in data.values():
        r["threshold"] = r["chosen"][r["selected_measure"]]["threshold"]
    return data


def check_crops(selection: dict) -> pd.DataFrame:
    rows = []
    for name in LABELS:
        s = selection[name]
        for label, (split_file, split) in CHECKS.items():
            scores, ds = score_split(REPO_ROOT / "experiments" / s["run"], split, split_file=split_file)
            labels, scaled = np.asarray(ds.labels), apply_temperature(scores, s["temperature"])
            stats = threshold_stats(confidence_score(np.exp(scaled), s["selected_measure"]),
                                    scaled.argmax(1) == labels, s["threshold"])
            low, high = stats.pop("selective_accuracy_ci95") or (None, None)
            raw, calibrated = calibration_report(scores, labels), calibration_report(scaled, labels)
            rows.append({"model": name, "set": label, "n": len(labels), "accuracy": raw["accuracy"],
                         "ece_raw": raw["ece"], "ece": calibrated["ece"], **stats, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def check_scenarios(selection: dict) -> pd.DataFrame:
    config = load_config("configs/pipeline/default.yaml")
    s = selection["retrained"]
    decision = DecisionConfig(measure=s["selected_measure"], threshold=s["threshold"])
    system = build_pipeline(replace(
        config, classifier_weights=f"experiments/{s['run']}/weights/best.pt", temperature=s["temperature"],
        pipeline=replace(config.pipeline, decision=decision)))
    rows = []
    for old in json.loads(BASELINE.read_text(encoding="utf-8")):
        name = old["source"]
        found, truth = system.process(read_image(SCENARIOS / name), name).cards, CONTENT[name]
        # ten sam detektor, więc wykrycia muszą być te same i w tej samej kolejności
        if not len(found) == len(old["cards"]) == len(truth):
            raise RuntimeError(f"{name}: inna liczba wykryć niż w F8-T8")
        for i, (card, before, true) in enumerate(zip(found, old["cards"], truth)):
            if not np.allclose(card.bbox, before["bbox"], atol=1.0):
                raise RuntimeError(f"{name}: wykrycie {i} w innym miejscu niż w F8-T8")
            for model, pred, score, certain in (
                    ("current", before["top_k"][0]["card"], before["score"], before["status"] == "pewna"),
                    ("retrained", card.top_k[0][0], card.score, card.status.value == "pewna")):
                rows.append({"model": model, "file": name, "index": i, "true": true, "pred": pred,
                             "score": round(score, 4), "certain": certain})
    return pd.DataFrame(rows)


def verify() -> None:
    if (OUT / "crops.csv").exists():
        raise SystemExit("Próg był już sprawdzony na zbiorach testowych")
    selection = read_selection()
    crops, scenarios = check_crops(selection), check_scenarios(selection)
    crops.to_csv(OUT / "crops.csv", index=False)
    scenarios.to_csv(OUT / "scenarios.csv", index=False)


def pipeline_table(selection: dict) -> pd.DataFrame:
    """Cały system z nowym progiem, z zapisanych rozpoznań E6b."""
    cards = pd.read_csv(REPO_ROOT / "experiments" / "e06b" / "cards.csv")
    own, s17 = cards["dataset"] == "own", cards["dataset"] == "s17"
    groups = {"S17, zasłonięte": s17 & cards["covered"], "S17, całe": s17 & ~cards["covered"],
              "S11, zasłonięte": own & cards["covered"], "własne bez S17": own,
              "zbiór publiczny": cards["dataset"] == "public"}
    rows = []
    for name in LABELS:
        s = selection[name]
        accepted = cards[COLUMNS[s["selected_measure"]]] >= s["threshold"]
        status = np.where(accepted, "pewna", "niepewna").astype(object)
        status[cards["pred"].isna()] = None
        data = cards.assign(status=status)
        for group, mask in groups.items():
            summary = e2e_summary(records(data[mask & (data["system"] == name)]))
            low, high = summary.pop("accuracy_ci95")
            rows.append({"group": group, "model": name, **summary, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def scenario_table(cards: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, data in cards.groupby("model"):
        real = data["true"].notna()
        correct = data["pred"] == data["true"]
        rows.append({"model": name, "cards": int(real.sum()),
                     "certain_correct": int((real & correct & data["certain"]).sum()),
                     "certain_wrong": int((real & ~correct & data["certain"]).sum()),
                     "uncertain": int((real & ~data["certain"]).sum()), "other": int((~real).sum()),
                     "other_certain": int((~real & data["certain"]).sum()),
                     "other_max_score": data.loc[~real, "score"].max()})
    return pd.DataFrame(rows)


def report() -> None:
    selection = read_selection()
    crops, scenarios = pd.read_csv(OUT / "crops.csv"), pd.read_csv(OUT / "scenarios.csv")
    tables = {"wybor": selection_table(selection), "wycinki": crops, "system": pipeline_table(selection),
              "scenariusze": scenario_table(scenarios)}
    (OUT / "tables").mkdir(exist_ok=True)
    with pd.option_context("display.width", 230, "display.max_columns", 30):
        for name, table in tables.items():
            table.to_csv(OUT / "tables" / f"{name}.csv", index=False)
            if name != "wybor":
                print(table.round(4).to_string(index=False), "\n")
    panels = []
    for name, label in LABELS.items():
        s = selection[name]
        plots.reliability([{"label": title, "bins": s[key]["bins"], "ece": s[key]["ece"]}
                           for title, key in (("przed", "raw"), ("po", "calibrated"))],
                          OUT / "plots" / f"niezawodnosc_{label}")
        curves = []
        for measure in MEASURES:
            coverage, risk = (100 * np.asarray(c) for c in s["curves"][measure])
            c = s["chosen"][measure]
            point = c and (100 * c["coverage"], 100 * (1 - c["selective_accuracy"]), c["threshold"],
                           measure == s["selected_measure"])
            curves.append({"label": MEASURE_LABELS[measure], "coverage": coverage, "risk": risk, "point": point})
        panels.append({"label": f"klasyfikator {label}", "curves": curves})
    target = yaml.safe_load(RULES.read_text(encoding="utf-8"))["target_accuracy"]
    plots.risk_coverage(panels, 100 * (1 - target), OUT / "plots" / "ryzyko_pokrycie")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("select", "verify", "report"))
    args = parser.parse_args(argv)
    {"select": select, "verify": verify, "report": report}[args.part]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
