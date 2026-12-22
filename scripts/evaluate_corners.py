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
from cardvision.evaluation.metrics_det import corner_error, match_detections
from cardvision.io.image_source import read_image
from cardvision.utils.experiment import REPO_ROOT

LIMITS = (0.02, 0.05)


def own_cards(split: str) -> list[tuple[Path, np.ndarray, list[float]]]:
    """Zdjęcia części podziału z narożnikami (N, 4, 2) i widoczną częścią każdej karty."""
    scenes = json.loads((REPO_ROOT / "data/splits/own_scenes_v1.json").read_text(encoding="utf-8"))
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
    args = parser.parse_args(argv)

    pipeline = build_pipeline(load_config(args.config))
    # (zasłonięta, błąd); None - karta nieznaleziona, nieskończoność - bez narożników
    rows: list[tuple[bool, float | None]] = []
    false = 0
    for path, corners, visible in own_cards(args.split) if args.split else scene_cards(args.scenes):
        cards = pipeline.process(read_image(path)).cards
        boxes = np.hstack([corners.min(axis=1), corners.max(axis=1)])
        matched = match_detections(boxes, [c.bbox for c in cards], [c.det_confidence for c in cards])
        false += int((matched < 0).sum())
        found = {int(j): c for j, c in zip(matched, cards) if j >= 0}
        for j, (true, part) in enumerate(zip(corners, visible)):
            card = found.get(j)
            error = None if card is None else (
                np.inf if card.corners is None else corner_error(card.corners, true))
            rows.append((part < 0.995, error))

    print("| karty | znalezione | z narożnikami | " + " | ".join(f"błąd < {v:.0%}" for v in LIMITS)
          + " | mediana błędu |\n|---|---|---|" + "---|" * (len(LIMITS) + 1))
    for name, covered in (("całe", False), ("zasłonięte", True)):
        errors = [e for c, e in rows if c == covered]
        found = np.array([e for e in errors if e is not None])
        known = found[np.isfinite(found)]
        shares = " | ".join(f"{(known < v).sum()}/{len(errors)}" for v in LIMITS)
        median = f"{np.median(known):.1%}" if len(known) else "—"
        print(f"| {name} | {len(found)}/{len(errors)} | {len(known)}/{len(errors)} | {shares} | {median} |")
    print(f"fałszywe detekcje: {false}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
