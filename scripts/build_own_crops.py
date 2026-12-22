"""Wycinki kart z własnych zdjęć do oceny klasyfikatora (F7-T8).

Z narożników w ``data/metadata/annotations.csv`` tworzy ``data/own/crops/<sesja>/<układ>_<karta>.png``
i listę ``data/metadata/crops.csv``.

    python scripts/build_own_crops.py
    python scripts/build_own_crops.py --overwrite
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from cardvision.datasets.annotations import card_pose, find_problems, read_annotations
from cardvision.datasets.own_crops import FIELDS, make_crops
from cardvision.datasets.own_index import OwnPhoto, load_own_photos
from cardvision.io.image_source import read_image

REPO_ROOT = Path(__file__).resolve().parents[1]
METADATA = REPO_ROOT / "data" / "metadata"
OWN = REPO_ROOT / "data" / "own"


def build_crops(metadata: Path, images_dir: Path, output_dir: Path, manifest: Path,
                overwrite: bool = False, workers: int = 4) -> list[dict]:
    photos = load_own_photos(metadata)
    annotations = read_annotations(metadata / "annotations.csv")
    poses = {p.file: [card_pose(a.points, p.size, p.focal, p.card_size)
                      for a in annotations.get(p.file, ())] for p in photos}
    problems = find_problems(annotations, {p.file: p.cards for p in photos},
                             {p.file: p.size for p in photos}, poses)
    if problems:
        raise ValueError("Błędy w anotacjach:\n" + "\n".join(problems))
    if not overwrite and (manifest.exists() or any(output_dir.glob("*/*.png"))):
        raise FileExistsError("Wycinki lub ich lista już istnieją; "
                              "nadpisanie wymaga opcji --overwrite")

    def process(photo: OwnPhoto) -> list[dict]:
        rows = []
        image = read_image(images_dir / photo.file)
        for row, crop in make_crops(photo, image, annotations[photo.file]):
            path = output_dir / row["file"]
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imencode(".png", crop)[1].tofile(path)
            rows.append(row)
        return rows

    with ThreadPoolExecutor(workers) as pool:
        rows = [row for part in pool.map(process, photos) for row in part]
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Wycinki kart z własnych zdjęć")
    parser.add_argument("--overwrite", action="store_true", help="nadpisz istniejące pliki")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        rows = build_crops(METADATA, OWN / "images", OWN / "crops", METADATA / "crops.csv",
                           args.overwrite, args.workers)
    except (ValueError, FileExistsError) as error:
        print(error, file=sys.stderr)
        return 1
    whole = Counter(r["card"] for r in rows if float(r["visible"]) == 1)
    print(f"Wycinki: {len(rows)}, całe karty: {whole.total()}, "
          f"najmniej na klasę: {min(whole.values())} ({len(whole)} klas)")
    for text, count in Counter(r["warnings"] for r in rows if r["warnings"]).items():
        print(f"  {text}: {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
