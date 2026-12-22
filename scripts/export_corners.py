"""Zbiór do treningu detektora z narożnikami kart, format YOLO pose (F7-T12).

Sceny syntetyczne mają dokładne narożniki w ``scenes.jsonl``. Zdjęcia rzeczywiste mają same
ramki, więc ich narożniki są oznaczone jako brakujące i uczą tylko położenia karty. Obrazy są
dowiązane, a nie kopiowane.

    python scripts/export_corners.py --synthetic v3 v4_fans --val v4_val
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np

from cardvision.geometry.corners import order_corners
from cardvision.utils.experiment import REPO_ROOT

# ujemna współrzędna oznacza brak punktu; Ultralytics odrzuca wartości poniżej -0,01
MISSING = " ".join(["-0.005"] * 8)


def scene_lines(scene: dict, size: int) -> str:
    """Wiersze etykiet sceny; kolejność narożników taka sama jak w prostowaniu karty."""
    lines = []
    for card in scene["cards"]:
        x0, y0, x1, y1 = np.asarray(card["bbox"]) / size
        # róg prostokąta wystaje o ułamek piksela poza zaokrąglony obrys, także przy brzegu kadru
        corners = (order_corners(card["corners"]) / size).clip(0, 1)
        values = [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0, *corners.ravel()]
        lines.append("0 " + " ".join(f"{v:.6f}" for v in values) + "\n")
    return "".join(lines)


def box_lines(text: str) -> str:
    return "".join(f"{line.strip()} {MISSING}\n" for line in text.splitlines() if line.strip())


def link(source: Path, target: Path) -> None:
    try:
        os.link(source, target)
    except OSError:   # inny dysk albo system plików bez dowiązań
        shutil.copy2(source, target)


def make_dirs(out: Path) -> tuple[Path, Path]:
    images, labels = out / "images", out / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    return images, labels


def export_scenes(source: Path, out: Path, size: int = 640) -> int:
    images, labels = make_dirs(out)
    n = 0
    with (source / "scenes.jsonl").open(encoding="utf-8") as f:
        for line in f:
            scene = json.loads(line)
            link(source / "images" / scene["image"], images / scene["image"])
            (labels / f"{Path(scene['image']).stem}.txt").write_text(
                scene_lines(scene, size), encoding="utf-8")
            n += 1
    return n


def export_real(source: Path, out: Path) -> int:
    n = 0
    for split in ("train", "val", "test"):
        images, labels = out / "images" / split, out / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for image in sorted((source / "images" / split).iterdir()):
            link(image, images / image.name)
            label = source / "labels" / split / f"{image.stem}.txt"
            (labels / label.name).write_text(box_lines(label.read_text(encoding="utf-8")), encoding="utf-8")
            n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--synthetic", nargs="+", required=True, help="katalogi w data/synthetic")
    parser.add_argument("--val", help="sceny używane tylko do walidacji")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "data" / "processed" / "detection_corners")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"{args.output} już istnieje; usuń go przed ponownym eksportem")

    n = export_real(REPO_ROOT / "data" / "processed" / "detection", args.output / "real")
    print(f"real: {n} zdjęć")
    for name in [*args.synthetic, *([args.val] if args.val else [])]:
        n = export_scenes(REPO_ROOT / "data" / "synthetic" / name, args.output / name)
        print(f"{name}: {n} scen")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
