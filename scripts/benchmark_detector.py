"""Porównanie wag detektora: metryki i czas detekcji na obraz (F5-T9).

Czas obejmuje całe ``YoloDetector.detect`` - letterbox, sieć, przeliczenie ramek i filtry -
dla jednego obrazu naraz, czyli tak, jak detektor pracuje w pipeline. Wczytanie pliku nie
jest liczone. Metryki liczone są z progiem 0.001 (AP) i z progiem z konfiguracji (P/R),
a czas z progiem z konfiguracji.

    python scripts/benchmark_detector.py models/detector/a.pt models/detector/b.pt --device 0
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch

from cardvision.datasets.index import read_yolo_labels
from cardvision.detection.yolo import YoloConfig, YoloDetector
from cardvision.evaluation.metrics_det import ImageResult, detection_summary

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_split(root: Path, split: str) -> list[tuple[np.ndarray, np.ndarray]]:
    """Obrazy BGR i ramki xyxy w pikselach."""
    data = []
    for path in sorted((root / "images" / split).iterdir()):
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        h, w = image.shape[:2]
        rows, _ = read_yolo_labels(root / "labels" / split / f"{path.stem}.txt")
        b = np.array([(r.cx, r.cy, r.w, r.h) for r in rows], np.float64).reshape(-1, 4)
        boxes = np.hstack([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2]) * [w, h, w, h]
        data.append((image, boxes))
    return data


def measure_time(detector: YoloDetector, images: list[np.ndarray], repeats: int, warmup: int) -> dict:
    # pierwsze wywołania obejmują inicjalizację CUDA i zawyżyłyby średnią
    for i in range(warmup):
        detector.detect(images[i % len(images)])
    times = []
    for _ in range(repeats):
        for image in images:
            start = time.perf_counter()
            detector.detect(image)   # wynik jest na CPU, więc GPU skończyło pracę
            times.append((time.perf_counter() - start) * 1000)
    return {"n": len(times), "median_ms": float(np.median(times)), "mean_ms": float(np.mean(times)),
            "p95_ms": float(np.percentile(times, 95))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights", nargs="+", help="pliki wag do porównania")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "detector" / "yolo.yaml")
    parser.add_argument("--data", type=Path, default=REPO_ROOT / "data" / "processed" / "detection")
    parser.add_argument("--split", default="val", choices=("train", "val", "test"))
    parser.add_argument("--device", help="np. 0, cpu; domyślnie z konfiguracji")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--out", type=Path, help="plik JSON z wynikami")
    args = parser.parse_args()

    cfg = YoloConfig.from_yaml(args.config)
    if args.device is not None:
        cfg = replace(cfg, device=args.device)
    data = load_split(args.data, args.split)
    images = [image for image, _ in data]

    results = []
    for weights in args.weights:
        base = replace(cfg, weights=weights)
        low = YoloDetector(replace(base, conf=0.001, max_det=300))
        metrics = detection_summary(
            [ImageResult.from_detections(boxes, low.detect(image)) for image, boxes in data], cfg.conf)
        del low
        detector = YoloDetector(base)
        timing = measure_time(detector, images, args.repeats, args.warmup)
        params = sum(p.numel() for p in detector.model.model.parameters())
        results.append({"weights": Path(weights).as_posix(), "params": params, **metrics, "time": timing})
        print(f"{Path(weights).name}: {params / 1e6:.2f} M parametrów, P {metrics['precision']:.4f}  "
              f"R {metrics['recall']:.4f}  mAP50 {metrics['mAP50']:.4f}  mAP50-95 {metrics['mAP50-95']:.4f}  "
              f"czas {timing['median_ms']:.1f} ms (mediana), {timing['p95_ms']:.1f} ms (p95)")

    if args.out:
        on_cpu = cfg.device == "cpu" or not torch.cuda.is_available()
        device = platform.processor() if on_cpu else torch.cuda.get_device_name()
        args.out.write_text(json.dumps({"split": args.split, "device": device, "results": results},
                                       indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
