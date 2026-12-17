"""Eksport zbioru detekcyjnego do formatu YOLO z jedną klasą (F5-T1).

Tworzy ``data/processed/detection/`` (obrazy, anotacje, ``dataset.yaml``) według podziału
``data/splits/detection_v1.json`` i zapisuje obrazy kontrolne z naniesionymi boxami.

    python scripts/export_detection.py
    python scripts/export_detection.py --preview 40 --seed 1
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np

from cardvision.datasets.index import read_yolo_labels
from cardvision.datasets.yolo_export import (
    SPLIT_NAMES,
    check_against_split,
    export_single_class,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT = REPO_ROOT / "data" / "splits" / "detection_v1.json"
DEFAULT_OUT = REPO_ROOT / "data" / "processed" / "detection"
DEFAULT_PREVIEW = REPO_ROOT / "data" / "interim" / "preview" / "detection_yolo"


def read_image(path: Path) -> np.ndarray:
    # imdecode/imencode zamiast imread/imwrite: ścieżka repozytorium zawiera znaki spoza ASCII
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Nie udało się wczytać {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    ok, buf = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Nie udało się zakodować obrazu {path}")
    buf.tofile(path)


def draw_boxes(image: np.ndarray, label_path: Path) -> np.ndarray:
    boxes, _ = read_yolo_labels(label_path)
    h, w = image.shape[:2]
    vis = image.copy()
    for b in boxes:
        x1, y1 = round((b.cx - b.w / 2) * w), round((b.cy - b.h / 2) * h)
        x2, y2 = round((b.cx + b.w / 2) * w), round((b.cy + b.h / 2) * h)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 200, 0), 2)
    cv2.putText(vis, f"{len(boxes)} box", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return vis


def save_previews(out_dir: Path, preview_dir: Path, count: int, seed: int) -> list[Path]:
    images = sorted(p for name in SPLIT_NAMES for p in (out_dir / "images" / name).iterdir())
    chosen = random.Random(seed).sample(images, min(count, len(images)))
    preview_dir.mkdir(parents=True, exist_ok=True)
    for old in preview_dir.glob("*.jpg"):
        old.unlink()
    saved = []
    for path in chosen:
        split = path.parent.name
        label = out_dir / "labels" / split / f"{path.stem}.txt"
        dst = preview_dir / f"{split}_{path.stem[:40]}.jpg"
        write_image(dst, draw_boxes(read_image(path), label))
        saved.append(dst)
    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--preview-dir", type=Path, default=DEFAULT_PREVIEW)
    parser.add_argument("--preview", type=int, default=20, help="liczba obrazów kontrolnych")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    split = json.loads(args.split.read_text(encoding="utf-8"))
    source_root = REPO_ROOT / split["root"]
    summary = export_single_class(args.split, source_root, args.out)

    for name in SPLIT_NAMES:
        print(f"{name}: {summary.images[name]} obrazów, {summary.boxes[name]} boxów")
    problems = check_against_split(summary, args.split)
    for p in problems:
        print(f"ROZBIEŻNOŚĆ {p}", file=sys.stderr)

    saved = save_previews(args.out, args.preview_dir, args.preview, args.seed)
    print(f"dataset.yaml: {args.out / 'dataset.yaml'}")
    print(f"obrazy kontrolne ({len(saved)}): {args.preview_dir}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
