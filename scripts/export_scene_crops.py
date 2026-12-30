"""Wycinki kart ze scen syntetycznych do treningu klasyfikatora (E6b, F10-T5b).

Karty, także zasłonięte, są prostowane tą samą funkcją co w potoku, z narożników zapisanych
w ``scenes.jsonl``. Powstaje też plik podziału: publiczny zbiór klasyfikacyjny uzupełniony
o te wycinki w ``train`` i ``val``; publiczny ``test`` zostaje bez zmian.

    python scripts/export_scene_crops.py --train v5 v5_fans --val v5_val
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from cardvision.config import load_config
from cardvision.detection.base import Detection
from cardvision.geometry.rectify import RectifyConfig, rectify
from cardvision.io.image_source import read_image
from cardvision.utils.experiment import REPO_ROOT

DATA = REPO_ROOT / "data"
PUBLIC = DATA / "splits" / "classification_v1.json"
OUT = DATA / "processed" / "scene_crops"
PREVIEW = DATA / "interim" / "preview" / "scene_crops.png"


def jitter_corners(corners: np.ndarray, std: float, rng: np.random.Generator) -> np.ndarray:
    """Przesunięcie narożników o ułamek przekątnej karty: detektor też nie trafia dokładnie."""
    corners = np.asarray(corners, np.float64)
    diagonal = max(np.linalg.norm(corners[2] - corners[0]), np.linalg.norm(corners[3] - corners[1]))
    return corners + rng.normal(0, std * diagonal, corners.shape)


def crop_scene(source: Path, scene: dict, out: Path, config: RectifyConfig, jitter: float) -> list[dict]:
    if not scene["cards"]:
        return []
    image = read_image(source / "images" / scene["image"])
    # ziarno sceny: wynik nie zależy od kolejności wątków
    rng = np.random.default_rng(scene["seed"])
    entries = []
    for i, card in enumerate(scene["cards"]):
        crop = rectify(image, Detection(tuple(card["bbox"]), 1.0,
                                        corners=jitter_corners(card["corners"], jitter, rng)), config)
        path = out / f"{Path(scene['image']).stem}_{i}.jpg"
        cv2.imencode(".jpg", crop.image, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(path)
        entries.append({"file": path.relative_to(DATA).as_posix(), "label": card["label"],
                        "visible": card["visible"], "rectified": crop.rectified})
    return entries


def export(name: str, config: RectifyConfig, jitter: float) -> list[dict]:
    source, out = DATA / "synthetic" / name, OUT / name
    out.mkdir(parents=True)
    scenes = [json.loads(line) for line in (source / "scenes.jsonl").read_text(encoding="utf-8").splitlines()]
    with ThreadPoolExecutor(8) as pool:
        return [e for part in pool.map(lambda s: crop_scene(source, s, out, config, jitter), scenes) for e in part]


def merge_splits(public: dict, train: list[dict], val: list[dict]) -> dict:
    """Wspólny plik podziału; ścieżki liczone od katalogu ``data``."""
    prefix = Path(public["root"]).relative_to("data").as_posix()
    splits = {name: [{"file": f"{prefix}/{e['file']}", "label": e["label"]} for e in entries]
              for name, entries in public["splits"].items()}
    splits["train"] += train
    splits["val"] += val
    return {"dataset": public["dataset"], "version": f"{public['version']}_scenes", "root": "data",
            "images": {k: len(v) for k, v in splits.items()}, "splits": splits}


def preview(entries: list[dict], path: Path, cols: int = 12, rows: int = 4) -> None:
    tiles = []
    for e in random.Random(0).sample(entries, cols * rows):
        image = read_image(DATA / e["file"])
        cv2.rectangle(image, (0, 0), (160, 24), (0, 0, 0), -1)
        cv2.putText(image, f"{e['label']} {e['visible']:.0%}", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
        tiles.append(image)
    grid = np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".png", grid)[1].tofile(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", nargs="+", required=True, help="katalogi w data/synthetic")
    parser.add_argument("--val", nargs="+", required=True, help="sceny do wyboru epoki")
    parser.add_argument("--jitter", type=float, default=0.015,
                        help="odchylenie przesunięcia narożnika jako ułamek przekątnej karty")
    args = parser.parse_args(argv)
    if OUT.exists():
        parser.error(f"{OUT} już istnieje; usuń go przed ponownym eksportem")

    config = load_config("configs/pipeline/default.yaml").pipeline.rectify
    parts = {name: export(name, config, args.jitter) for name in [*args.train, *args.val]}
    train = [e for n in args.train for e in parts[n]]
    val = [e for n in args.val for e in parts[n]]
    split = merge_splits(json.loads(PUBLIC.read_text(encoding="utf-8")), train, val)
    split["jitter"] = args.jitter
    (OUT / "split.json").write_text(json.dumps(split), encoding="utf-8")

    for name, entries in parts.items():
        covered = sum(e["visible"] < 0.99 for e in entries)
        print(f"{name}: {len(entries)} kart, zasłonięte {covered / len(entries):.1%}, "
              f"bez prostowania {sum(not e['rectified'] for e in entries)}")
    counts = Counter(e["label"] for e in split["splits"]["train"])
    print(f"podział: {split['images']}, klas w train {len(counts)}, na klasę {min(counts.values())}-{max(counts.values())}")
    preview(train, PREVIEW)
    print(f"podgląd: {PREVIEW}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
