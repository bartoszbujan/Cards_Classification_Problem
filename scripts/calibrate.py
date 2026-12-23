"""Kalibracja pewności klasyfikatora (temperature scaling) na zbiorze walidacyjnym.

Zapisuje w katalogu przebiegu ``metrics/calibration_<podział>.json``
i ``plots/reliability_<podział>.png``. Wyznaczoną temperaturę wpisuje się ręcznie do
``classifier.temperature`` w ``configs/pipeline/default.yaml``.

    python scripts/calibrate.py --run experiments/2026-12-17_f4-t9_resnet18_s42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from cardvision.classification.calibration import (
    apply_temperature,
    calibration_report,
    fit_temperature,
    plot_reliability,
)
from cardvision.classification.evaluate import score_split
from cardvision.utils.experiment import REPO_ROOT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="katalog przebiegu")
    parser.add_argument("--config", type=Path,
                        default=REPO_ROOT / "configs/experiments/calibration.yaml")
    parser.add_argument("--device", help="np. cuda, cpu; domyślnie cuda, jeśli dostępna")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    split = cfg["split"]
    if split.startswith("test"):
        parser.error(f"kalibracja na zbiorze testowym jest niedozwolona: {split}")
    device = torch.device(args.device) if args.device else None
    scores, ds = score_split(args.run, split, device)
    # zaokrąglenie przed pomiarem, żeby raport dotyczył wartości wpisanej do konfiguracji
    temperature = round(fit_temperature(scores, ds.labels), 4)
    scaled = apply_temperature(scores, temperature)
    if (scaled.argmax(1) != scores.argmax(1)).any():
        raise RuntimeError("Kalibracja zmieniła rozpoznania")
    raw = calibration_report(scores, ds.labels, cfg["n_bins"])
    calibrated = calibration_report(scaled, ds.labels, cfg["n_bins"])

    result = {"split": split, "n": len(ds), "n_bins": cfg["n_bins"],
              "temperature": temperature, "raw": raw, "calibrated": calibrated}
    out = args.run / "metrics" / f"calibration_{split}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    plot = plot_reliability(
        {f"Bez kalibracji ({split})": raw, f"Po kalibracji ({split})": calibrated},
        args.run / "plots" / f"reliability_{split}.png")
    print(f"{split}: n = {len(ds)}, T = {temperature}")
    print(f"  {'':15s} {'przed':>7s} {'po':>7s}")
    for key in ("accuracy", "mean_confidence", "ece", "nll"):
        print(f"  {key:15s} {raw[key]:7.4f} {calibrated[key]:7.4f}")
    print(f"  {out}\n  {plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
