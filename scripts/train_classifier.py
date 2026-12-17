"""Trening klasyfikatora z pliku konfiguracji (F4-T8).

Tworzy katalog ``experiments/<data>_<eksperyment>_<wariant>_s<ziarno>/`` z pełną
konfiguracją, opisem środowiska, logiem treningu, metrykami i najlepszymi wagami.

    python scripts/train_classifier.py --config configs/classifier/resnet18.yaml
    python scripts/train_classifier.py --config configs/classifier/simple_cnn.yaml \\
        --experiment e01 --seed 1
    python scripts/train_classifier.py --config configs/classifier/resnet18.yaml \\
        --epochs 2 --out data/interim/runs      # krótka próba poza experiments/
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import yaml

from cardvision.classification.train import train_run


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment", default="dev",
                        help="identyfikator eksperymentu w nazwie katalogu, np. e01")
    parser.add_argument("--variant", help="wariant w nazwie katalogu; domyślnie nazwa pliku")
    parser.add_argument("--seed", type=int, help="nadpisuje training.seed")
    parser.add_argument("--epochs", type=int, help="nadpisuje training.epochs")
    parser.add_argument("--augmentation", help="nadpisuje data.augmentation (ścieżka YAML)")
    parser.add_argument("--out", type=Path, help="katalog nadrzędny przebiegów; domyślnie experiments/")
    parser.add_argument("--device", help="np. cuda, cpu; domyślnie cuda, jeśli dostępna")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    training = cfg.setdefault("training", {})
    if args.seed is not None:
        training["seed"] = args.seed
    if args.epochs is not None:
        training["epochs"] = args.epochs
    if args.augmentation is not None:
        cfg.setdefault("data", {})["augmentation"] = args.augmentation

    device = torch.device(args.device) if args.device else None
    run_dir, summary = train_run(cfg, args.experiment, args.variant or args.config.stem,
                                 root=args.out, device=device)
    print(f"Katalog przebiegu: {run_dir}")
    print(f"val_acc {summary['val_acc']:.4f}  val_loss {summary['val_loss']:.4f}  "
          f"najlepsza epoka {summary['best_epoch']}/{summary['epochs_run']}  "
          f"czas {summary['train_time_s']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
