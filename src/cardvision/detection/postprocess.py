"""Filtrowanie detekcji: pole, proporcje, prostokątność, NMS.

Funkcje działają na liście ``Detection`` niezależnie od detektora, który ją zwrócił.
"""

from __future__ import annotations

import cv2
import numpy as np

from cardvision.detection.base import Detection


def contour_area(contour: np.ndarray) -> float:
    return float(cv2.contourArea(np.asarray(contour, np.float32).reshape(-1, 1, 2)))


def min_rect_sides(contour: np.ndarray) -> tuple[float, float]:
    """Boki (dłuższy, krótszy) najmniejszego obróconego prostokąta obejmującego kontur."""
    (_, _), (w, h), _ = cv2.minAreaRect(np.asarray(contour, np.float32).reshape(-1, 1, 2))
    return max(w, h), min(w, h)


def rectangularity(contour: np.ndarray) -> float:
    """Pole konturu / pole obróconego prostokąta; 1 dla idealnego prostokąta."""
    long_side, short_side = min_rect_sides(contour)
    rect_area = long_side * short_side
    if rect_area <= 0:
        return 0.0
    return min(1.0, contour_area(contour) / rect_area)


def _area(d: Detection) -> float:
    # pole konturu, gdy jest - ramka obróconej karty jest wyraźnie większa od samej karty
    return contour_area(d.contour) if d.contour is not None else d.area


def filter_area(dets: list[Detection], image_area: float,
                min_frac: float, max_frac: float) -> list[Detection]:
    return [d for d in dets if min_frac <= _area(d) / image_area <= max_frac]


def filter_aspect(dets: list[Detection], min_aspect: float, max_aspect: float) -> list[Detection]:
    """Proporcja liczona z obróconego prostokąta, więc nie zależy od obrotu karty.

    Detekcje bez konturu (np. z YOLO) przechodzą bez zmian: proporcja ramki
    równoległej do osi zmienia się z obrotem karty i nie nadaje się do tego filtra.
    """
    out = []
    for d in dets:
        if d.contour is None:
            out.append(d)
            continue
        long_side, short_side = min_rect_sides(d.contour)
        if short_side > 0 and min_aspect <= long_side / short_side <= max_aspect:
            out.append(d)
    return out


def filter_rectangularity(dets: list[Detection], min_value: float) -> list[Detection]:
    return [d for d in dets if d.contour is None or rectangularity(d.contour) >= min_value]


def iou(a: tuple, b: tuple) -> float:
    """IoU dwóch ramek xyxy."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(dets: list[Detection], iou_threshold: float) -> list[Detection]:
    """Zachłanne NMS: od najpewniejszej, odrzuca ramki o IoU > progu z już przyjętymi."""
    kept: list[Detection] = []
    for d in sorted(dets, key=lambda x: x.det_confidence, reverse=True):
        if all(iou(d.bbox, k.bbox) <= iou_threshold for k in kept):
            kept.append(d)
    return kept
