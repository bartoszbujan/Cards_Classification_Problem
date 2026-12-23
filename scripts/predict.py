"""Rozpoznawanie kart na zdjęciu albo w katalogu zdjęć.

Wypisuje karty z pewnością i czasy etapów, a w katalogu wyjściowym zapisuje obrazy
z obrysami (``images/``), ``results.json`` i ``results.csv``.

    python scripts/predict.py --input zdjecie.jpg
    python scripts/predict.py --input katalog --recursive --output results/predictions/test
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from cardvision.config import ConfigError, build_pipeline, load_config
from cardvision.evaluation.pipeline_eval import median_times
from cardvision.io.image_source import open_source
from cardvision.io.writers import draw_result, write_csv, write_image, write_json
from cardvision.pipeline.result import CardStatus, FrameResult
from cardvision.utils.experiment import REPO_ROOT

DEFAULT_CONFIG = REPO_ROOT / "configs" / "pipeline" / "default.yaml"
DEFAULT_OUTPUT = REPO_ROOT / "results" / "predictions"


def format_times(times: dict[str, float]) -> str:
    return ", ".join(f"{stage} {ms:.1f}" for stage, ms in times.items()) + " ms"


def describe(result: FrameResult) -> str:
    # kody kart zamiast symboli: konsola Windows przy przekierowaniu nie zapisze znaku pik
    lines = [f"{result.source}: kart {len(result.cards)}"
             + (f" ({'; '.join(result.warnings)})" if result.warnings else "")]
    for card in result.cards:
        notes = [] if card.rectified else ["bez prostowania"]
        notes += card.warnings
        if card.status is CardStatus.UNCERTAIN:
            text = "?   " + " / ".join(f"{name} {p:.1%}" for name, p in card.hypotheses)
        else:
            text = f"{card.card:3s} {card.confidence:6.1%}"
        lines.append(f"  {text}"
                     + (f"  ({'; '.join(notes)})" if notes else ""))
    lines.append(f"  czas: {format_times({**result.times_ms, 'razem': result.total_ms})}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True, help="plik obrazu albo katalog")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--recursive", action="store_true", help="także podkatalogi")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    root = args.input if args.input.is_dir() else args.input.parent
    images_dir = args.output / "images"
    try:
        source = open_source(args.input, recursive=args.recursive, on_error="skip")
        if any((images_dir / p.relative_to(root)).resolve() == p.resolve() for p in source.paths):
            raise ValueError(f"Zapis w {images_dir} nadpisałby zdjęcia wejściowe")
        pipeline = build_pipeline(load_config(args.config))
    except (OSError, ConfigError, ValueError) as e:
        print(f"Błąd: {e}", file=sys.stderr)
        return 2

    results = []
    for image, meta in source:
        rel = meta.path.relative_to(root)
        result = pipeline.process(image, rel.as_posix())
        write_image(images_dir / rel, draw_result(image, result))
        print(describe(result))
        results.append(result)
    if not results:
        print("Błąd: nie udało się odczytać żadnego obrazu", file=sys.stderr)
        return 1

    write_json(args.output / "results.json", results)
    write_csv(args.output / "results.csv", results)
    if len(results) > 1:
        print(f"obrazy: {len(results)}, karty: {sum(len(r.cards) for r in results)}; "
              f"mediana czasu bez pierwszego obrazu: {format_times(median_times(results))}")
    print(f"wyniki: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
