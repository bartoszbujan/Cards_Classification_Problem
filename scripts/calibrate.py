"""Pomiar kalibracji pewności klasyfikatora na zbiorze walidacyjnym.

Zapisuje w katalogu przebiegu ``metrics/calibration_<podział>.json``
i ``plots/reliability_<podział>.png``.

    python scripts/calibrate.py --run experiments/2026-12-17_f4-t9_resnet18_s42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import yaml

from cardvision.classification.calibration import calibration_report, plot_reliability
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
    report = calibration_report(scores, ds.labels, cfg["n_bins"])

    result = {"split": split, "n": len(ds), "n_bins": cfg["n_bins"], "raw": report}
    out = args.run / "metrics" / f"calibration_{split}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    plot = plot_reliability(report, args.run / "plots" / f"reliability_{split}.png",
                            f"Bez kalibracji ({split})")
    print(f"{split}: n = {len(ds)}")
    for key in ("accuracy", "mean_confidence", "ece", "nll"):
        print(f"  {key:15s} {report[key]:.4f}")
    print(f"  {out}\n  {plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
