"""Ocena kształtu konturu i filtrowanie detekcji: pole, NMS.

Kształt oceniany jest względem czworokąta dopasowanego do konturu, a nie obróconego
prostokąta - karta w perspektywie jest trapezem i miary oparte na prostokącie
odrzucały ją (F3-T8).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from cardvision.detection.base import Detection
from cardvision.geometry.corners import CornerConfig, find_corners


def contour_area(contour: np.ndarray) -> float:
    return float(cv2.contourArea(np.asarray(contour, np.float32).reshape(-1, 1, 2)))


@dataclass(frozen=True)
class QuadShape:
    fit: float      # pole konturu / pole czworokąta, w [0, 1]; 1 - kontur jest czworokątem
    aspect: float   # średni dłuższy bok / średni krótszy bok czworokąta, >= 1
    method: str     # polygon | min_area_rect, jak w geometry.corners


def quad_shape(contour: np.ndarray, approx_eps: float = 0.02) -> QuadShape | None:
    """Dopasowanie konturu do czworokąta; None, gdy nie da się wyznaczyć 4 narożników.

    Proporcja z uśrednionych przeciwległych boków jest mniej czuła na perspektywę niż
    proporcja obróconego prostokąta (skrócenie jednego boku częściowo się znosi),
    ale jej nie usuwa - dlatego zakres w konfiguracji jest szeroki.
    """
    quad = find_corners(contour, CornerConfig(approx_eps=approx_eps))
    if quad is None:
        return None
    c = quad.corners
    quad_area = contour_area(c)
    if quad_area <= 0:
        return None
    sides = np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)
    # order_corners ustawia krótszy bok karty jako pierwszy, więc aspect >= 1
    aspect = (sides[1] + sides[3]) / (sides[0] + sides[2])
    fit = min(1.0, contour_area(contour) / quad_area)
    return QuadShape(fit, float(aspect), quad.method)


def _area(d: Detection) -> float:
    # pole konturu, gdy jest - ramka obróconej karty jest wyraźnie większa od samej karty
    return contour_area(d.contour) if d.contour is not None else d.area


def filter_area(dets: list[Detection], image_area: float,
                min_frac: float, max_frac: float) -> list[Detection]:
    return [d for d in dets if min_frac <= _area(d) / image_area <= max_frac]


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
