"""Ewaluacja całego pipeline'u na zbiorze z anotacjami ramek i kart.

Zapisuje ``summary.json`` (metryki, w tym end-to-end, i czasy etapów) oraz ``cards.csv`` (karta z anotacji,
rozpoznanie i pewność; fałszywa detekcja ma pustą kolumnę ``true``). Sam klasyfikator
ocenia ``evaluate.py``.

    python scripts/evaluate_pipeline.py
    python scripts/evaluate_pipeline.py --config configs/pipeline/default.yaml --split val

Zbiór testowy służy wyłącznie do końcowej ewaluacji - nie do wyboru modelu ani parametrów.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from cardvision.config import ConfigError, build_pipeline, load_config
from cardvision.evaluation.metrics_e2e import e2e_summary, latency_summary
from cardvision.evaluation.pipeline_eval import (load_annotated, match_cards, median_times,
                                                 pipeline_summary)
from cardvision.io.image_source import read_image
from cardvision.utils.experiment import REPO_ROOT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path,
                        default=REPO_ROOT / "configs" / "pipeline" / "default.yaml")
    parser.add_argument("--split-file", type=Path,
                        default=REPO_ROOT / "data" / "splits" / "detection_v1.json")
    parser.add_argument("--split", default="val", help="nazwa części z pliku podziału")
    parser.add_argument("--iou", type=float, default=0.5, help="próg IoU dopasowania ramek")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "pipeline_eval")
    args = parser.parse_args(argv)

    try:
        samples = load_annotated(args.split_file, args.split)
        config = load_config(args.config)
        pipeline = build_pipeline(config)
    except (OSError, ConfigError, ValueError) as e:
        print(f"Błąd: {e}", file=sys.stderr)
        return 2

    results, rows = [], []
    for sample in samples:
        image = read_image(sample.path)
        result = pipeline.process(image, sample.file)
        h, w = image.shape[:2]
        rows += match_cards(result, sample.boxes_xyxy(w, h), sample.cards, args.iou)
        results.append(result)

    summary = {"split_file": args.split_file.name, "split": args.split, "images": len(results), "iou": args.iou,
               "detector": config.detector, "classifier": config.classifier,
               "classifier_weights": config.classifier_weights,
               "device": str(pipeline.classifier.device),
               **pipeline_summary(rows), "median_times_ms": median_times(results),
               "e2e": e2e_summary(rows), "latency_ms": latency_summary(results)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(rows).to_csv(args.output / "cards.csv", index=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"wyniki: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
