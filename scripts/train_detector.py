"""Trening detektora YOLO z pliku konfiguracji (F5-T5).

Tworzy katalog ``experiments/<data>_<eksperyment>_<wariant>_s<ziarno>/`` z konfiguracją,
opisem środowiska, logiem, metrykami (``metrics/summary.json``, ``results.csv``),
wykresami i najlepszymi wagami; kopia wag trafia do ``models/detector/``.

    python scripts/train_detector.py --config configs/detector/yolo_n.yaml --experiment f5-t5
    python scripts/train_detector.py --config configs/detector/yolo_n.yaml \\
        --epochs 1 --fraction 0.05 --out data/interim/runs      # krótka próba poza experiments/
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import yaml

from cardvision.detection.train_yolo import train_run


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--experiment", default="dev",
                        help="identyfikator eksperymentu w nazwie katalogu, np. f5-t5")
    parser.add_argument("--variant", help="wariant w nazwie katalogu; domyślnie nazwa pliku")
    parser.add_argument("--seed", type=int, help="nadpisuje train.seed")
    parser.add_argument("--epochs", type=int, help="nadpisuje train.epochs")
    parser.add_argument("--fraction", type=float, help="ułamek zbioru treningowego (próby)")
    parser.add_argument("--out", type=Path, help="katalog nadrzędny przebiegów; domyślnie experiments/")
    parser.add_argument("--device", help="np. 0, cpu; domyślnie wybór Ultralytics")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    train = cfg.setdefault("train", {})
    if args.seed is not None:
        train["seed"] = args.seed
    if args.epochs is not None:
        train["epochs"] = args.epochs
    if args.fraction is not None:
        train["fraction"] = args.fraction

    run_dir, summary = train_run(cfg, args.experiment, args.variant or args.config.stem,
                                 root=args.out, device=args.device)
    v = summary["val"]
    print(f"Katalog przebiegu: {run_dir}")
    print(f"val: P {v['precision']:.4f}  R {v['recall']:.4f}  mAP50 {v['mAP50']:.4f}  "
          f"mAP50-95 {v['mAP50-95']:.4f}  najlepsza epoka {summary['best_epoch']}/"
          f"{summary['epochs_run']}  czas {summary['train_time_s']:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
