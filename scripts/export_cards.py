"""Zbiór do treningu detektora jednoetapowego z 52 klasami kart, format YOLO (F10-T4).

Obrazy i ramki te same co w zbiorze detektora z narożnikami, inna jest tylko etykieta: indeks
karty z ``labels.py`` zamiast jednej klasy. Obrazy są dowiązane, a nie kopiowane.

    python scripts/export_cards.py --synthetic v5 v5_fans --val v5_val
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from export_corners import link, make_dirs

from cardvision.datasets.index import read_yolo_labels
from cardvision.evaluation.pipeline_eval import load_annotated
from cardvision.io.image_source import read_image
from cardvision.labels import CARDS, card_to_index
from cardvision.utils.experiment import REPO_ROOT

SPLIT_FILE = REPO_ROOT / "data" / "splits" / "detection_v1.json"
PREVIEW = REPO_ROOT / "data" / "interim" / "preview" / "detection_cards.png"


def label_lines(cards: list[str], boxes: np.ndarray) -> str:
    """Wiersze YOLO z ramek ``cx, cy, w, h`` znormalizowanych do [0, 1]."""
    return "".join(f"{card_to_index(card)} " + " ".join(f"{v:.6f}" for v in box) + "\n"
                   for card, box in zip(cards, boxes, strict=True))


def scene_lines(scene: dict, size: int) -> str:
    boxes = np.array([c["bbox"] for c in scene["cards"]], np.float64).reshape(-1, 4) / size
    centered = np.hstack([(boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]])
    return label_lines([c["label"] for c in scene["cards"]], centered)


def export_scenes(source: Path, out: Path, size: int = 640) -> int:
    images, labels = make_dirs(out)
    scenes = [json.loads(line) for line in
              (source / "scenes.jsonl").read_text(encoding="utf-8").splitlines()]
    for scene in scenes:
        link(source / "images" / scene["image"], images / scene["image"])
        (labels / f"{Path(scene['image']).stem}.txt").write_text(scene_lines(scene, size), encoding="utf-8")
    return len(scenes)


def export_real(split_file: Path, out: Path) -> int:
    n = 0
    for split in ("train", "val", "test"):
        images, labels = out / "images" / split, out / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for sample in load_annotated(split_file, split):
            link(sample.path, images / sample.path.name)
            (labels / f"{sample.path.stem}.txt").write_text(
                label_lines(list(sample.cards), sample.boxes), encoding="utf-8")
            n += 1
    return n


def compare_boxes(cards_dir: Path, reference: Path) -> tuple[int, Counter]:
    """Liczba ramek i klas; błąd, gdy pliki albo ramki różnią się od zbioru z jedną klasą."""
    ours = {p.relative_to(cards_dir): p for p in cards_dir.rglob("*.txt")}
    theirs = {p.relative_to(reference): p for p in reference.rglob("*.txt")}
    if set(ours) != set(theirs):
        raise ValueError(f"Inne pliki etykiet w {cards_dir} i {reference}")
    classes: Counter = Counter()
    for rel, path in ours.items():
        rows, bad = read_yolo_labels(path)
        # zbiór z narożnikami ma w wierszu także punkty; porównywane są tylko ramki
        other = [[float(v) for v in line.split()[1:5]]
                 for line in theirs[rel].read_text(encoding="utf-8").splitlines() if line.strip()]
        boxes = [[b.cx, b.cy, b.w, b.h] for b in rows]
        if bad or len(boxes) != len(other) or (boxes and not np.allclose(boxes, other, atol=2e-6)):
            raise ValueError(f"Inne ramki w {path}")
        classes.update(CARDS[b.cls] for b in rows)
    return sum(classes.values()), classes


def preview(folders: list[Path], path: Path, per_folder: int = 4, seed: int = 0) -> None:
    rng, rows = random.Random(seed), []
    for folder in folders:
        row = []
        for image_path in rng.sample(sorted(folder.iterdir()), per_folder):
            image = cv2.resize(read_image(image_path), (480, 480))
            label = Path(str(image_path.parent).replace("images", "labels")) / f"{image_path.stem}.txt"
            for b in read_yolo_labels(label)[0]:
                x0, y0 = int((b.cx - b.w / 2) * 480), int((b.cy - b.h / 2) * 480)
                x1, y1 = int((b.cx + b.w / 2) * 480), int((b.cy + b.h / 2) * 480)
                cv2.rectangle(image, (x0, y0), (x1, y1), (0, 200, 0), 2)
                for color, width in (((0, 0, 0), 4), ((0, 255, 255), 2)):
                    cv2.putText(image, CARDS[b.cls], (x0 + 4, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX,
                                0.7, color, width)
            row.append(image)
        rows.append(np.hstack(row))
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(path.suffix, np.vstack(rows))[1].tofile(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--synthetic", nargs="+", required=True, help="katalogi w data/synthetic")
    parser.add_argument("--val", help="sceny używane tylko do walidacji")
    parser.add_argument("--reference", type=Path,
                        default=REPO_ROOT / "data" / "processed" / "detection_corners_v5",
                        help="zbiór z jedną klasą, z którym porównywane są ramki")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "processed" / "detection_cards")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"{args.output} już istnieje; usuń go przed ponownym eksportem")

    counts = {"real": export_real(SPLIT_FILE, args.output / "real")}
    for name in [*args.synthetic, *([args.val] if args.val else [])]:
        counts[name] = export_scenes(REPO_ROOT / "data" / "synthetic" / name, args.output / name)
    train: Counter = Counter()
    for name, n in counts.items():
        boxes, classes = compare_boxes(args.output / name / "labels", args.reference / name / "labels")
        print(f"{name}: {n} obrazów, {boxes} kart, {len(classes)} klas, ramki zgodne z {args.reference.name}")
        if name in args.synthetic:
            train += classes
    train += compare_boxes(args.output / "real" / "labels" / "train",
                           args.reference / "real" / "labels" / "train")[1]
    low, high = min(train, key=train.get), max(train, key=train.get)
    print(f"train: {len(train)} klas, najmniej {low} ({train[low]}), najwięcej {high} ({train[high]})")
    preview([args.output / "real" / "images" / "train",
             *(args.output / n / "images" for n in args.synthetic)], PREVIEW)
    print(f"podgląd: {PREVIEW}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
