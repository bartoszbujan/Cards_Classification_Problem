"""Podgląd wycinania kart (F3-T10): obraz -> detekcja -> narożniki -> prostowanie.

Dla każdego obrazu zapisuje obraz z naniesionymi konturami i numerami kart oraz
wyprostowane wycinki; dodatkowo zestawienie wszystkich wycinków na jednej planszy
i tabelę ``summary.csv`` (metoda prostowania, pewność detekcji, miary jakości).
Wyniki służą do ręcznej kontroli - liczbę poprawnie wyprostowanych kart ocenia się
na planszy.

    python scripts/preview_cards.py data/own/decks --recursive
    python scripts/preview_cards.py zdjecie.jpg --out data/interim/preview/test
"""

from __future__ import annotations

import argparse
import csv
import logging
from pathlib import Path

import cv2
import numpy as np
import yaml

from cardvision.detection.contour import ContourConfig, ContourDetector
from cardvision.geometry.corners import CornerConfig
from cardvision.geometry.rectify import RectifyConfig, rectify
from cardvision.io.image_source import open_source
from cardvision.preprocessing.quality import QualityConfig, assess

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PIPELINE = REPO_ROOT / "configs" / "pipeline" / "default.yaml"
DEFAULT_DETECTOR = REPO_ROOT / "configs" / "detector" / "contour.yaml"
DEFAULT_OUT = REPO_ROOT / "data" / "interim" / "preview"

# kolory konturów wg metody prostowania (BGR)
METHOD_COLORS = {"polygon": (0, 200, 0), "min_area_rect": (0, 165, 255), "crop": (0, 0, 255)}
GRID_COLS = 10


def write_image(path: Path, image: np.ndarray) -> None:
    # imencode + tofile: cv2.imwrite nie obsługuje ścieżek ze znakami spoza ASCII
    ok, buf = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Nie udało się zakodować obrazu {path}")
    buf.tofile(path)


def annotate(image: np.ndarray, detections, results) -> np.ndarray:
    vis = image.copy()
    thickness = max(2, round(max(image.shape[:2]) / 400))
    for i, (det, res) in enumerate(zip(detections, results)):
        color = METHOD_COLORS[res.method]
        pts = det.contour if det.contour is not None else np.array(
            [[det.bbox[0], det.bbox[1]], [det.bbox[2], det.bbox[1]],
             [det.bbox[2], det.bbox[3]], [det.bbox[0], det.bbox[3]]])
        cv2.polylines(vis, [np.round(pts).astype(np.int32)], True, color, thickness)
        if res.corners is not None:
            # narożnik 0 = lewy górny wycinka - pokazuje, jak karta zostanie obrócona
            x, y = np.round(res.corners[0]).astype(int)
            cv2.circle(vis, (x, y), thickness * 4, (0, 0, 255), -1)
        cx, cy = np.round(pts.mean(axis=0)).astype(int)
        cv2.putText(vis, str(i), (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, thickness * 0.8,
                    (255, 0, 0), thickness * 2)
    return vis


def label_tile(crop: np.ndarray, text: str, warn: bool) -> np.ndarray:
    tile = crop.copy()
    cv2.rectangle(tile, (0, 0), (tile.shape[1], 18), (0, 0, 0), -1)
    cv2.putText(tile, text, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                (0, 0, 255) if warn else (255, 255, 255), 1)
    return tile


def make_grid(tiles: list[np.ndarray]) -> np.ndarray:
    blank = np.zeros_like(tiles[0])
    rows = []
    for i in range(0, len(tiles), GRID_COLS):
        row = tiles[i:i + GRID_COLS]
        rows.append(np.hstack(row + [blank] * (GRID_COLS - len(row))))
    return np.vstack(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", type=Path, help="plik obrazu albo katalog")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--pipeline-config", type=Path, default=DEFAULT_PIPELINE)
    parser.add_argument("--detector-config", type=Path, default=DEFAULT_DETECTOR)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    pipeline = yaml.safe_load(args.pipeline_config.read_text(encoding="utf-8"))
    detector = ContourDetector(ContourConfig.from_yaml(args.detector_config))
    corner_cfg = CornerConfig(**pipeline["geometry"]["corners"])
    rectify_cfg = RectifyConfig.from_dict(pipeline["geometry"]["rectify"])
    quality_cfg = QualityConfig(**pipeline["quality"])

    source = open_source(args.input, recursive=args.recursive, on_error="skip")
    crops_dir = args.out / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    (args.out / "annotated").mkdir(exist_ok=True)

    rows, tiles = [], []
    for image, meta in source:
        stem = f"{meta.index:03d}_{meta.path.stem}"
        detections = detector.detect(image)
        results = [rectify(image, d, rectify_cfg, corner_cfg) for d in detections]
        write_image(args.out / "annotated" / f"{stem}.jpg", annotate(image, detections, results))

        for i, (det, res) in enumerate(zip(detections, results)):
            quality = assess(res.image, quality_cfg)
            crop_name = f"{stem}_{i}.png"
            write_image(crops_dir / crop_name, res.image)
            tiles.append(label_tile(res.image, f"{meta.index}/{i} {res.method[:4]}",
                                    warn=not res.rectified or not quality.ok))
            rows.append({
                "image": meta.path.as_posix(), "image_index": meta.index, "card": i,
                "crop": crop_name, "det_confidence": round(det.det_confidence, 4),
                "bbox": " ".join(f"{v:.1f}" for v in det.bbox),
                "rectified": res.rectified, "method": res.method,
                "sharpness": round(quality.sharpness, 4), "brightness": round(quality.brightness, 1),
                "warnings": "; ".join(quality.warnings),
            })
        logging.info("%s: %d kart", meta.path.name, len(detections))

    fields = ["image", "image_index", "card", "crop", "det_confidence", "bbox",
              "rectified", "method", "sharpness", "brightness", "warnings"]
    with (args.out / "summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter=";")
        writer.writeheader()
        writer.writerows(rows)
    if tiles:
        write_image(args.out / "crops_grid.jpg", make_grid(tiles))

    n_images = len(source)
    n_rect = sum(r["rectified"] for r in rows)
    n_warn = sum(bool(r["warnings"]) for r in rows)
    print(f"Obrazy: {n_images}, detekcje: {len(rows)}, wyprostowane: {n_rect}, "
          f"crop awaryjny: {len(rows) - n_rect}, z ostrzeżeniem jakości: {n_warn}")
    print(f"Wyniki: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
