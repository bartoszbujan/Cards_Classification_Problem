"""Generowanie scen syntetycznych do treningu detektora (F5-T2).

Przy pierwszym uruchomieniu buduje pulę wyprostowanych kart ze zdjęć zbioru detekcyjnego
(``pool_dir``), potem składa sceny do ``<output_dir>/<name>/``: obrazy, anotacje YOLO
z jedną klasą i ``scenes.jsonl`` z parametrami każdej sceny (do E10b/E10c i E12).

    python scripts/generate_synthetic.py --count 20 --name probe --preview 20
    python scripts/generate_synthetic.py --count 5000 --name v1
    python scripts/generate_synthetic.py --count 2000 --name v4_fans --seed 100000 --fans 1
    python scripts/generate_synthetic.py --count 150 --name f075_t37 --seed 300000 --focal 0.75 --tilt 37 37
    python scripts/generate_synthetic.py --count 5000 --name v5 --any-direction --focal 0.7 1.6
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

from cardvision.datasets.index import read_yolo_labels
from cardvision.datasets.yolo_export import label_path_for
from cardvision.detection.contour import ContourConfig, ContourDetector
from cardvision.synth.backgrounds import BackgroundPool, list_background_files
from cardvision.synth.cards import (
    CardSample,
    classification_samples,
    detection_label,
    extract_detection_cards,
    filter_clean,
    read_pool_index,
    to_card_aspect,
    write_pool_index,
)
from cardvision.synth.compose import SceneComposer, SynthConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "data" / "synthetic.yaml"
PREVIEW_DIR = REPO_ROOT / "data" / "interim" / "preview" / "synthetic"


def read_image(path: Path) -> np.ndarray:
    # imdecode/imencode zamiast imread/imwrite: ścieżka repozytorium zawiera znaki spoza ASCII
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Nie udało się wczytać {path}")
    return image


def write_image(path: Path, image: np.ndarray, params: list[int] | None = None) -> None:
    ok, buf = cv2.imencode(path.suffix, image, params or [])
    if not ok:
        raise OSError(f"Nie udało się zakodować obrazu {path}")
    buf.tofile(path)


def build_detection_pool(cfg: dict, pool_dir: Path) -> list[CardSample]:
    split = json.loads((REPO_ROOT / cfg["detection_split"]).read_text(encoding="utf-8"))
    root = REPO_ROOT / split["root"]
    names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))["names"]
    detector = ContourDetector(ContourConfig.from_yaml(REPO_ROOT / cfg["detector_config"]))
    out_dir = pool_dir / "detection"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    samples, n_boxes = [], 0
    for entry in split["splits"]["train"]:
        boxes, _ = read_yolo_labels(root / label_path_for(entry["file"]))
        n_boxes += len(boxes)
        image = read_image(root / entry["file"])
        stem = Path(entry["file"]).stem
        for i, (cls, card) in enumerate(extract_detection_cards(image, boxes, detector, **cfg["pool"])):
            path = out_dir / f"{stem}_{i}.png"
            write_image(path, card)
            samples.append(CardSample(path, detection_label(names, cls), "detection"))
    write_pool_index(pool_dir / "detection.csv", samples, REPO_ROOT)
    print(f"Pula detekcyjna: {len(samples)} wyprostowanych kart z {n_boxes} ramek "
          f"({len(samples) / max(n_boxes, 1):.1%})")
    return samples


def draw_scene(image: np.ndarray, scene) -> np.ndarray:
    vis = image.copy()
    for d in scene.distractors:
        cv2.polylines(vis, [np.round(d.corners).astype(np.int32)], True, (200, 0, 200), 1)
    for c in scene.cards:
        x0, y0, x1, y1 = (round(v) for v in c.bbox)
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 220, 0), 2)
        cv2.polylines(vis, [np.round(c.corners).astype(np.int32)], True, (255, 120, 0), 1)
        cv2.putText(vis, f"{c.label} {c.visible:.2f}", (x0 + 3, y0 + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
    cv2.putText(vis, f"tilt {scene.tilt_deg:.0f}  {scene.background}", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return vis


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--count", type=int, required=True, help="liczba scen")
    parser.add_argument("--name", default="v1", help="podkatalog w output_dir")
    parser.add_argument("--seed", type=int, help="ziarno zamiast wartości z konfiguracji")
    parser.add_argument("--fans", type=float, help="udział scen z wachlarzem zamiast wartości z konfiguracji")
    parser.add_argument("--focal", type=float, nargs="+", metavar="F",
                        help="ogniskowa / bok obrazu zamiast wartości z konfiguracji; dwie liczby = zakres")
    parser.add_argument("--any-direction", action="store_true", help="losowy kierunek pochylenia kamery")
    parser.add_argument("--tilt", type=float, nargs=2, metavar=("OD", "DO"),
                        help="zakres pochylenia kamery w stopniach zamiast wartości z konfiguracji")
    parser.add_argument("--rebuild-pool", action="store_true", help="zbuduj od nowa pulę kart detekcyjnych")
    parser.add_argument("--overwrite", action="store_true", help="nadpisz istniejący katalog wyjściowy")
    parser.add_argument("--preview", type=int, default=0, help="ile scen zapisać z naniesionymi ramkami")
    args = parser.parse_args()

    with args.config.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.fans is not None:
        cfg["scene"].setdefault("fan", {})["prob"] = args.fans
    if args.focal is not None:
        if len(args.focal) > 2:
            parser.error("--focal przyjmuje jedną albo dwie liczby")
        cfg["scene"]["focal"] = args.focal if len(args.focal) == 2 else args.focal[0]
    if args.any_direction:
        cfg["scene"]["any_direction"] = True
    if args.tilt is not None:
        cfg["scene"]["tilt_deg"] = args.tilt
    synth_cfg = SynthConfig.from_dict(cfg["scene"])
    seed = cfg["seed"] if args.seed is None else args.seed

    out_dir = REPO_ROOT / cfg["output_dir"] / args.name
    if out_dir.exists():
        if not args.overwrite:
            print(f"Katalog {out_dir} już istnieje (--overwrite, żeby go nadpisać)", file=sys.stderr)
            return 1
        shutil.rmtree(out_dir)

    pool_dir = REPO_ROOT / cfg["pool_dir"]
    pool_index = pool_dir / "detection.csv"
    if args.rebuild_pool or not pool_index.exists():
        det_cards = build_detection_pool(cfg, pool_dir)
    else:
        det_cards = read_pool_index(pool_index, REPO_ROOT)
    cls_split = json.loads((REPO_ROOT / cfg["classification_split"]).read_text(encoding="utf-8"))
    cls_all = classification_samples(cls_split, REPO_ROOT / cls_split["root"])

    def load(sample: CardSample) -> np.ndarray:
        return to_card_aspect(read_image(sample.path))

    cls_cards = filter_clean(cls_all, load, cfg["pool"]["max_dark_edge"])
    print(f"Pula klasyfikacyjna: {len(cls_cards)} z {len(cls_all)} wycinków z czystym marginesem")

    bg_files = list_background_files(REPO_ROOT / cfg["backgrounds_dir"])
    if not bg_files:
        print("Brak zdjęć teł - wszystkie tła będą proceduralne", file=sys.stderr)
    backgrounds = BackgroundPool(bg_files, synth_cfg.image_size, cfg["backgrounds"]["procedural_prob"],
                                 cfg["backgrounds"].get("pattern_prob", 0.0))

    composer = SceneComposer(synth_cfg, det_cards, cls_cards, backgrounds, load)
    img_dir, lab_dir = out_dir / "images", out_dir / "labels"
    img_dir.mkdir(parents=True)
    lab_dir.mkdir()
    if args.preview:
        PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    counts, sources = Counter(), Counter()
    quality = [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg["jpeg_quality"])]
    with (out_dir / "scenes.jsonl").open("w", encoding="utf-8") as meta:
        for i in range(args.count):
            scene = composer.compose(seed + i)
            name = f"synth_{i:06d}"
            write_image(img_dir / f"{name}.jpg", scene.image, quality)
            (lab_dir / f"{name}.txt").write_text(scene.yolo_lines(), encoding="utf-8")
            meta.write(json.dumps({"image": f"{name}.jpg", **scene.meta()}, ensure_ascii=False) + "\n")
            counts[len(scene.cards)] += 1
            sources.update(c.source for c in scene.cards)
            if i < args.preview:
                write_image(PREVIEW_DIR / f"{args.name}_{name}.jpg", draw_scene(scene.image, scene))

    with (out_dir / "config.yaml").open("w", encoding="utf-8") as f:
        yaml.safe_dump({**cfg, "seed": seed, "count": args.count}, f, allow_unicode=True, sort_keys=False)

    print(f"Zapisano {args.count} scen do {out_dir}")
    print("Kart na scenę:", dict(sorted(counts.items())))
    print("Źródła wycinków:", dict(sources))
    return 0


if __name__ == "__main__":
    sys.exit(main())
