"""Ewaluacja wytrenowanego klasyfikatora z katalogu przebiegu.

Zapisuje w katalogu przebiegu: ``metrics/eval_<podział>.json``, ``per_class_<podział>.csv``,
``predictions_<podział>.csv`` oraz w ``plots/`` macierze pomyłek i planszę błędów.

    python scripts/evaluate.py --run experiments/2026-12-17_f4-t9_resnet18_s42
    python scripts/evaluate.py --run experiments/... --split test
    python scripts/evaluate.py --run experiments/... --split-file data/splits/own_crops_v1.json --split test

Zbiór testowy służy wyłącznie do końcowej ewaluacji - nie do wyboru modelu ani parametrów.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cardvision.classification.evaluate import describe, evaluate_run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="katalog przebiegu")
    parser.add_argument("--split-file", type=Path,
                        help="inny zbiór niż w konfiguracji przebiegu, np. własny")
    parser.add_argument("--split", default="val", help="nazwa części z pliku podziału")
    parser.add_argument("--device", help="np. cuda, cpu; domyślnie cuda, jeśli dostępna")
    args = parser.parse_args(argv)

    device = torch.device(args.device) if args.device else None
    summary = evaluate_run(args.run, args.split, device, split_file=args.split_file)
    print(describe(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
