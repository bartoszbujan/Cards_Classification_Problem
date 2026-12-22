"""Kontrola anotacji własnych zdjęć i eksport do formatu YOLO (F7-T7).

    python scripts/export_annotations.py --session S01 --preview results/annotations
    python scripts/export_annotations.py

Z opcją ``--session`` tylko sprawdza wybrane sesje. Eksport wymaga kompletu bez błędów
i zapisuje ``data/own/labels/`` oraz ``data/own/data.yaml`` (52 klasy).
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from cardvision.datasets.annotations import (bounding_box, card_pose, find_problems,
                                             read_annotations, visible_fractions)
from cardvision.datasets.own_index import OwnPhoto, load_own_photos
from cardvision.geometry.rectify import warp_card
from cardvision.io.image_source import read_image
from cardvision.labels import CARDS, card_to_index

REPO_ROOT = Path(__file__).resolve().parents[1]
METADATA = REPO_ROOT / "data" / "metadata"
OWN = REPO_ROOT / "data" / "own"


def export_yolo(photos: list[OwnPhoto], annotations: dict, root: Path) -> None:
    labels = root / "labels"
    labels.mkdir(parents=True, exist_ok=True)
    for photo in photos:
        w, h = photo.size
        lines = []
        for a in annotations[photo.file]:
            x0, y0, x1, y1 = bounding_box(a, w, h)
            lines.append(f"{card_to_index(a.card)} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} "
                         f"{(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n")
        (labels / f"{Path(photo.file).stem}.txt").write_text("".join(lines), encoding="utf-8")
    config = {"path": ".", "test": "images", "nc": len(CARDS), "names": list(CARDS)}
    (root / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def save_preview(photos: list[OwnPhoto], annotations: dict, out_dir: Path) -> None:
    """Wyprostowane karty z podpisem, jedna plansza na sesję."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tiles = defaultdict(list)
    for photo in photos:
        cards = annotations.get(photo.file, [])
        if not cards:
            continue
        image = read_image(OWN / "images" / photo.file)
        for a in cards:
            tile = np.full((254, 170, 3), 255, np.uint8)
            tile[25:249, 5:165] = warp_card(image, a.points, (160, 224))[0]
            cv2.putText(tile, f"{a.card} {photo.layout_id}", (5, 19), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (200, 0, 200), 2)
            tiles[photo.session_id].append(tile)
    for session_id, items in tiles.items():
        items += [np.full_like(items[0], 255)] * (-len(items) % 11)
        rows = [np.hstack(items[i:i + 11]) for i in range(0, len(items), 11)]
        cv2.imencode(".jpg", np.vstack(rows))[1].tofile(out_dir / f"{session_id}.jpg")


def main() -> int:
    parser = argparse.ArgumentParser(description="Kontrola i eksport anotacji")
    parser.add_argument("--session", nargs="+", help="sprawdź tylko te sesje, bez eksportu")
    parser.add_argument("--preview", type=Path, help="katalog na plansze z wyprostowanymi kartami")
    args = parser.parse_args()

    photos = load_own_photos(METADATA)
    annotations = read_annotations(METADATA / "annotations.csv")
    if args.session:
        photos = [p for p in photos if p.session_id in args.session]
        annotations = {p.file: annotations[p.file] for p in photos if p.file in annotations}
    poses = {p.file: [card_pose(a.points, p.size, p.focal, p.card_size)
                      for a in annotations.get(p.file, ())] for p in photos}

    sessions = defaultdict(list)
    for p in photos:
        visible = visible_fractions(annotations.get(p.file, ()))
        sessions[p.session_id] += zip(poses[p.file], visible, strict=True)
    print("sesja  karty  pochylenie telefonu  kąt karty  błąd (mediana, maks.)  min. widoczna część")
    for session_id, items in sessions.items():
        if not items:
            print(f"{session_id}    0")
            continue
        tilt = [pose.camera_tilt for pose, _ in items]
        view = [pose.view_angle for pose, _ in items]
        error = [pose.error for pose, _ in items]
        print(f"{session_id}    {len(items):3}    {np.median(tilt):5.1f} (mediana)"
              f"      {min(view):4.1f}-{max(view):4.1f}"
              f"   {np.median(error):.2%}, {max(error):.2%}"
              f"          {min(v for _, v in items):.2f}")

    if args.preview:
        save_preview(photos, annotations, args.preview)
    problems = find_problems(annotations, {p.file: p.cards for p in photos},
                             {p.file: p.size for p in photos}, poses)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    if not args.session:
        export_yolo(photos, annotations, OWN)
        print(f"Zapisano anotacje {len(photos)} zdjęć")
    return 0


if __name__ == "__main__":
    sys.exit(main())
