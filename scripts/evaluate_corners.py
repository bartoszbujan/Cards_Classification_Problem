"""Dokładność narożników wyznaczanych przez potok (F7-T12).

Błąd karty to największe przesunięcie narożnika podzielone przez przekątną karty; numeracja
narożników nie ma znaczenia. Klasyfikator wytrzymuje błąd ok. 2%.

    python scripts/evaluate_corners.py --split tune
    python scripts/evaluate_corners.py --scenes data/synthetic/v4_val --config configs/pipeline/default.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from cardvision.config import build_pipeline, load_config
from cardvision.datasets.annotations import read_annotations, visible_fractions
from cardvision.evaluation.corner_eval import LIMITS, corner_rows, corner_summary
from cardvision.io.image_source import read_image
from cardvision.utils.experiment import REPO_ROOT


def own_cards(split: str) -> list[tuple[Path, np.ndarray, list[float]]]:
    """Zdjęcia części podziału z narożnikami (N, 4, 2) i widoczną częścią każdej karty."""
    scenes = json.loads((REPO_ROOT / "data/splits/own_scenes_v2.json").read_text(encoding="utf-8"))
    annotations = read_annotations(REPO_ROOT / "data/metadata/annotations.csv")
    out = []
    for entry in scenes["splits"][split]:
        cards = annotations[Path(entry["file"]).name]
        out.append((REPO_ROOT / scenes["root"] / entry["file"], np.array([c.points for c in cards]),
                    visible_fractions(cards)))
    return out


def scene_cards(folder: Path) -> list[tuple[Path, np.ndarray, list[float]]]:
    out = []
    for line in (folder / "scenes.jsonl").read_text(encoding="utf-8").splitlines():
        scene = json.loads(line)
        out.append((folder / "images" / scene["image"],
                    np.array([c["corners"] for c in scene["cards"]]).reshape(-1, 4, 2),
                    [c["visible"] for c in scene["cards"]]))
    return out


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "pipeline" / "default.yaml")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--split", help="część podziału własnych zdjęć")
    source.add_argument("--scenes", type=Path, help="katalog scen syntetycznych")
    parser.add_argument("--output", type=Path, help="plik JSON z wynikami")
    args = parser.parse_args(argv)

    pipeline = build_pipeline(load_config(args.config))
    rows: list[dict] = []
    false = 0
    for path, corners, visible in own_cards(args.split) if args.split else scene_cards(args.scenes):
        part, wrong = corner_rows(pipeline.process(read_image(path)).cards, corners, visible)
        rows += part
        false += wrong
    summary = corner_summary(rows)

    print("| karty | znalezione | z narożnikami | " + " | ".join(f"błąd < {v:.0%}" for v in LIMITS)
          + " | mediana błędu |\n|---|---|---|" + "---|" * (len(LIMITS) + 1))
    for name, key in (("całe", "whole"), ("zasłonięte", "covered")):
        s = summary[key]
        n = s["cards"]
        shares = " | ".join(f"{s[f'below_{v:.0%}']}/{n}" for v in LIMITS)
        median = "—" if s["median_error"] is None else f"{s['median_error']:.1%}"
        print(f"| {name} | {s['found']}/{n} | {s['with_corners']}/{n} | {shares} | {median} |")
    print(f"fałszywe detekcje: {false}")
    if args.output:
        args.output.write_text(json.dumps(
            {"config": args.config.as_posix(), "source": args.split or args.scenes.as_posix(),
             **summary, "false_detections": false}, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
