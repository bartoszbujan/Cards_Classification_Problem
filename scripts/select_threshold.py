"""Wybór progu pewności na zbiorze walidacyjnym i jednorazowe sprawdzenie na testowych.

    python scripts/select_threshold.py --run experiments/2026-12-17_f4-t9_resnet18_s42
    python scripts/select_threshold.py --run experiments/... --verify

Bez ``--verify`` porównuje miary pewności na walidacji i zapisuje ``metrics/threshold_val.json``,
``metrics/threshold_val.csv`` oraz ``plots/risk_coverage_val.png``. Wybraną miarę i próg wpisuje się
ręcznie do sekcji ``decision`` w konfiguracji potoku. ``--verify`` mierzy ten próg na zbiorach
testowych i zapisuje ``metrics/threshold_verify.json``; istniejącego pliku nie nadpisuje.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from cardvision.classification.calibration import apply_temperature, calibration_report
from cardvision.classification.evaluate import score_split
from cardvision.classification.selective import (
    MEASURES,
    area_under_risk_coverage,
    choose_threshold,
    confidence_score,
    plot_risk_coverage,
    risk_coverage_curve,
    threshold_stats,
)
from cardvision.config import load_config
from cardvision.utils.experiment import REPO_ROOT


def choose_measure(chosen: dict, min_gain: float) -> str | None:
    """Maksimum, chyba że margines daje wyraźnie większe pokrycie albo tylko on spełnia cel."""
    if chosen["max"] is None:
        return "margin" if chosen["margin"] else None
    gain = chosen["margin"]["coverage"] - chosen["max"]["coverage"] if chosen["margin"] else 0
    return "margin" if gain >= min_gain else "max"


def select(run: Path, cfg: dict, temperature: float, device) -> None:
    split = cfg["split"]
    if split.startswith("test"):
        raise SystemExit(f"Wybór progu na zbiorze testowym jest niedozwolony: {split}")
    scores, ds = score_split(run, split, device)
    probs = np.exp(apply_temperature(scores, temperature))
    correct = probs.argmax(1) == np.array(ds.labels)
    grid = cfg["thresholds"]
    count = round((grid["stop"] - grid["start"]) / grid["step"]) + 1
    thresholds = np.linspace(grid["start"], grid["stop"], count).round(4)

    tables, chosen, curves, aurc = {}, {}, {}, {}
    for measure in MEASURES:
        values = confidence_score(probs, measure)
        tables[measure] = [threshold_stats(values, correct, t) for t in thresholds]
        chosen[measure] = choose_threshold(tables[measure], cfg["target_accuracy"])
        curves[measure] = risk_coverage_curve(values, correct)
        aurc[measure] = area_under_risk_coverage(values, correct)
    best = choose_measure(chosen, cfg["min_coverage_gain"])
    result = {
        "split": split, "n": len(ds), "temperature": temperature,
        "target_accuracy": cfg["target_accuracy"], "min_coverage_gain": cfg["min_coverage_gain"],
        "selected_measure": best, "aurc": aurc, "chosen": chosen}
    (run / "metrics" / f"threshold_{split}.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    table = pd.concat([pd.DataFrame(rows).assign(measure=m) for m, rows in tables.items()])
    table[["ci_low", "ci_high"]] = [ci or (None, None) for ci in table.pop("selective_accuracy_ci95")]
    table.round(4).to_csv(run / "metrics" / f"threshold_{split}.csv", index=False)
    plot_risk_coverage(curves, chosen, cfg["target_accuracy"],
                       run / "plots" / f"risk_coverage_{split}.png",
                       f"Krzywa ryzyko–pokrycie ({split})")

    print(f"{split}: n = {len(ds)}, T = {temperature}, cel {cfg['target_accuracy']:.0%}")
    for measure in MEASURES:
        print(f"  {measure:7s} AURC {aurc[measure]:.5f}  {describe(chosen[measure])}")
    print(f"  wybrana miara: {best}")


def describe(row: dict | None) -> str:
    if row is None:
        return "żaden próg nie spełnia celu"
    if not row["accepted"]:
        return f"próg {row['threshold']:.2f}: nic nie przyjęto"
    low, high = row["selective_accuracy_ci95"]
    return (f"próg {row['threshold']:.2f}: pokrycie {row['coverage']:.1%}, dokładność przyjętych "
            f"{row['selective_accuracy']:.2%} ({low:.1%}-{high:.1%}), błędy przyjęte "
            f"{row['accepted_errors']}, poprawne odrzucone {row['rejected_correct']}")


def verify(run: Path, cfg: dict, system, device) -> None:
    out = run / "metrics" / "threshold_verify.json"
    if out.exists():
        raise SystemExit(f"Próg był już sprawdzony na zbiorach testowych: {out}")
    decision = system.pipeline.decision
    if decision is None:
        raise SystemExit("Brak sekcji decision w konfiguracji potoku")
    results = {}
    for part in cfg["verify"]:
        scores, ds = score_split(run, part["split"], device, split_file=part.get("split_file"))
        scaled = apply_temperature(scores, system.temperature)
        labels = np.array(ds.labels)
        stats = threshold_stats(confidence_score(np.exp(scaled), decision.measure),
                                scaled.argmax(1) == labels, decision.threshold)
        raw, calibrated = (calibration_report(s, labels) for s in (scores, scaled))
        results[part["name"]] = {
            "n": len(ds), "accuracy": raw["accuracy"], "ece_raw": raw["ece"],
            "ece_calibrated": calibrated["ece"], "nll_raw": raw["nll"],
            "nll_calibrated": calibrated["nll"], **stats}
    out.write_text(json.dumps({"measure": decision.measure, "threshold": decision.threshold,
                               "temperature": system.temperature, "splits": results},
                              indent=2, ensure_ascii=False), encoding="utf-8")
    for name, r in results.items():
        print(f"{name}: n = {r['n']}, dokładność {r['accuracy']:.2%}, "
              f"ECE {r['ece_raw']:.3f} -> {r['ece_calibrated']:.3f}\n  {describe(r)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="katalog przebiegu")
    parser.add_argument("--config", type=Path,
                        default=REPO_ROOT / "configs/experiments/threshold.yaml")
    parser.add_argument("--verify", action="store_true",
                        help="jednorazowy pomiar wybranego progu na zbiorach testowych")
    parser.add_argument("--device", help="np. cuda, cpu; domyślnie cuda, jeśli dostępna")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    system = load_config(cfg["pipeline"])
    if Path(system.classifier_weights).stem != args.run.name:
        parser.error(f"temperatura w {cfg['pipeline']} dotyczy wag {system.classifier_weights}, "
                     f"a nie przebiegu {args.run.name}")
    device = torch.device(args.device) if args.device else None
    if args.verify:
        verify(args.run, cfg, system, device)
    else:
        select(args.run, cfg, system.temperature, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
