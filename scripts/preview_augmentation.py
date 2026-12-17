"""Podgląd polityk augmentacji (F4-T3): siatka zaugmentowanych obrazów z etykietami.

Dla każdej polityki zapisuje planszę ``<polityka>.png`` z tymi samymi obrazami
ze zbioru treningowego, żeby dało się porównać polityki obraz po obrazie. Etykieta
jest pod obrazem, a nie na nim, żeby nie zasłaniać indeksu narożnego.

    python scripts/preview_augmentation.py
    python scripts/preview_augmentation.py --policies full --count 64 --seed 1
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np

from cardvision.classification.augment import load_augmentation
from cardvision.classification.dataset import CardDataset
from cardvision.labels import index_to_card

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT = REPO_ROOT / "data" / "splits" / "classification_v1.json"
AUG_DIR = REPO_ROOT / "configs" / "augmentation"
DEFAULT_OUT = REPO_ROOT / "data" / "interim" / "augmentation"
POLICIES = ["none", "geometric", "photometric", "full", "full_with_flip"]
LABEL_H = 22


def write_image(path: Path, image: np.ndarray) -> None:
    # imencode + tofile: cv2.imwrite nie obsługuje ścieżek ze znakami spoza ASCII
    ok, buf = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Nie udało się zakodować obrazu {path}")
    buf.tofile(path)


def tile(image_rgb: np.ndarray, label: str) -> np.ndarray:
    h, w = image_rgb.shape[:2]
    out = np.full((h + LABEL_H, w, 3), 255, np.uint8)
    out[:h] = image_rgb[:, :, ::-1]
    cv2.putText(out, label, (4, h + LABEL_H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 0), 1, cv2.LINE_AA)
    return out


def grid(tiles: list[np.ndarray], cols: int, gap: int = 4) -> np.ndarray:
    h, w = tiles[0].shape[:2]
    rows = -(-len(tiles) // cols)
    out = np.full((rows * (h + gap) + gap, cols * (w + gap) + gap, 3), 200, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        y, x = gap + r * (h + gap), gap + c * (w + gap)
        out[y:y + h, x:x + w] = t
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--split", default="train")
    parser.add_argument("--policies", nargs="+", default=POLICIES)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--cols", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    ds = CardDataset(args.split_file, args.split)
    indices = random.Random(args.seed).sample(range(len(ds)), min(args.count, len(ds)))
    images = [ds.load_image(i) for i in indices]
    labels = [index_to_card(ds.labels[i]) for i in indices]

    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.policies:
        aug = load_augmentation(AUG_DIR / f"{name}.yaml", seed=args.seed)
        tiles = [tile(aug(img), lab) for img, lab in zip(images, labels)]
        path = args.out / f"{name}.png"
        write_image(path, grid(tiles, args.cols))
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
