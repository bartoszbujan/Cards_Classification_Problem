"""Pula wycinków kart do generatora scen (F5-T2).

Dwa źródła, oba wyłącznie z podziału ``train``:

* zbiór klasyfikacyjny - wycinki są przeskalowane przez autora zbioru do kwadratu, więc
  wystarczy przywrócić im proporcję karty,
* zbiór detekcyjny - prawdziwe zdjęcia; kartę wycinam detektorem konturowym w obrębie
  ramki z anotacji i prostuję jak w pipeline'ie (F3-T7). Karty, których nie udało się
  wyprostować, są pomijane, bo crop awaryjny zawiera tło.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from cardvision.datasets.index import Box
from cardvision.detection.base import CardDetector, Detection
from cardvision.detection.postprocess import iou
from cardvision.geometry.rectify import RectifyConfig, rectify
from cardvision.labels import parse_label

CARD_SIZE = (200, 280)   # (szerokość, wysokość) wycinka w puli, proporcja 1:1,4


@dataclass(frozen=True)
class CardSample:
    path: Path
    label: str       # np. "QH"
    source: str      # classification | detection


def to_card_aspect(image: np.ndarray, size: tuple[int, int] = CARD_SIZE) -> np.ndarray:
    """Skaluje wycinek do proporcji karty (cofa rozciągnięcie do kwadratu)."""
    interp = cv2.INTER_AREA if image.shape[0] > size[1] else cv2.INTER_LINEAR
    return cv2.resize(image, size, interpolation=interp)


def rounded_rect_outline(size: tuple[int, int], radius: float, points_per_arc: int = 8) -> np.ndarray:
    """Obrys karty z zaokrąglonymi rogami jako wielokąt (N, 2), zgodnie z ruchem wskazówek."""
    w, h = size
    r = float(min(radius, w / 2, h / 2))
    # środki łuków i kąty początkowe: TL, TR, BR, BL
    corners = [((r, r), 180), ((w - r, r), 270), ((w - r, h - r), 0), ((r, h - r), 90)]
    pts = []
    for (cx, cy), start in corners:
        for t in np.linspace(start, start + 90, points_per_arc):
            a = np.deg2rad(t)
            pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return np.asarray(pts, dtype=np.float64)


def card_mask(size: tuple[int, int], radius: float) -> np.ndarray:
    """Maska float32 w [0, 1] karty o zaokrąglonych rogach."""
    w, h = size
    # rysowanie w 4x większej skali daje wygładzoną krawędź łuków
    k = 4
    big = np.zeros((h * k, w * k), np.uint8)
    outline = np.round(rounded_rect_outline(size, radius, 16) * k).astype(np.int32)
    cv2.fillPoly(big, [outline], 255)
    return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def dark_edge_fraction(card: np.ndarray, strip: float = 0.03, corner_skip: float = 0.15,
                       dark_ratio: float = 0.6) -> float:
    """Największy udział ciemnych pikseli w zewnętrznym pasku jednej z czterech krawędzi.

    Margines karty jest jasny, więc ciemny pasek przy krawędzi oznacza fragment tła albo
    sąsiedniej karty w wycinku. Narożniki pomijam - tam leżą indeksy. "Ciemny" jest
    liczony względem bieli tej samej karty (90. percentyl), co uniezależnia test od
    oświetlenia zdjęcia.
    """
    gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    sy, sx = max(1, round(h * strip)), max(1, round(w * strip))
    cy, cx = round(h * corner_skip), round(w * corner_skip)
    threshold = dark_ratio * np.percentile(gray, 90)
    edges = (gray[:sy, cx:w - cx], gray[h - sy:, cx:w - cx],
             gray[cy:h - cy, :sx], gray[cy:h - cy, w - sx:])
    return max(float((e < threshold).mean()) for e in edges)


def _box_to_pixels(box: Box, w: int, h: int) -> tuple[float, float, float, float]:
    return ((box.cx - box.w / 2) * w, (box.cy - box.h / 2) * h,
            (box.cx + box.w / 2) * w, (box.cy + box.h / 2) * h)


def extract_detection_cards(image: np.ndarray, boxes: tuple[Box, ...], detector: CardDetector,
                            margin: float = 0.1, min_iou: float = 0.8, max_dark_edge: float = 0.1,
                            size: tuple[int, int] = CARD_SIZE) -> list[tuple[int, np.ndarray]]:
    """Wyprostowane karty z jednego zdjęcia zbioru detekcyjnego.

    Detektor uruchamiam na wycinku wokół każdej ramki, a nie na całym zdjęciu - sąsiednie
    karty często się stykają i wtedy kontur obejmuje kilka kart naraz. Kontur musi
    pokrywać ramkę z anotacji (``min_iou``), inaczej to fragment karty albo cień.
    Wycinki z fragmentem sąsiedniej karty przy krawędzi odrzuca ``max_dark_edge``.
    Zwraca listę (klasa z anotacji, wycinek BGR).
    """
    h, w = image.shape[:2]
    # bez wyboru orientacji, żeby pula kart była taka sama jak w v2-v5
    cfg = RectifyConfig(size=size, orient_focal=None)
    out = []
    for box in boxes:
        x0, y0, x1, y1 = _box_to_pixels(box, w, h)
        mx, my = (x1 - x0) * margin, (y1 - y0) * margin
        cx0, cy0 = max(0, int(x0 - mx)), max(0, int(y0 - my))
        cx1, cy1 = min(w, int(np.ceil(x1 + mx))), min(h, int(np.ceil(y1 + my)))
        crop = image[cy0:cy1, cx0:cx1]
        if crop.size == 0:
            continue
        target = (x0 - cx0, y0 - cy0, x1 - cx0, y1 - cy0)
        best: Detection | None = None
        best_iou = 0.0
        for det in detector.detect(crop):
            score = iou(det.bbox, target)
            if score > best_iou:
                best, best_iou = det, score
        if best is None or best_iou < min_iou:
            continue
        card = rectify(crop, best, cfg)
        if card.rectified and dark_edge_fraction(card.image) <= max_dark_edge:
            out.append((box.cls, card.image))
    return out


def write_pool_index(path: Path, samples: list[CardSample], root: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label", "source"])
        for s in samples:
            writer.writerow([s.path.relative_to(root).as_posix(), s.label, s.source])


def read_pool_index(path: Path, root: Path) -> list[CardSample]:
    with path.open(encoding="utf-8", newline="") as f:
        return [CardSample(root / row["file"], row["label"], row["source"]) for row in csv.DictReader(f)]


def classification_samples(split: dict, dataset_root: Path) -> list[CardSample]:
    """Wycinki z podziału train zbioru klasyfikacyjnego (bez kopiowania plików)."""
    return [CardSample(dataset_root / e["file"], e["label"], "classification")
            for e in split["splits"]["train"]]


def filter_clean(samples: list[CardSample], loader: Callable[[CardSample], np.ndarray],
                 max_dark_edge: float) -> list[CardSample]:
    """Odrzuca wycinki z tłem przy krawędzi (patrz ``dark_edge_fraction``)."""
    return [s for s in samples if dark_edge_fraction(loader(s)) <= max_dark_edge]


def detection_label(class_names: list[str], cls: int) -> str:
    return parse_label(class_names[cls])
