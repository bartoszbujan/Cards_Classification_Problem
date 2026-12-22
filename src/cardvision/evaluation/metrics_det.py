"""Metryki detekcji kart (sekcja 10.1 planu): IoU, dopasowanie, precision, recall, mAP.

Detektor ma jedną klasę, więc mAP jest po prostu AP tej klasy. Definicje jak w COCO:
dopasowanie zachłanne od najpewniejszej detekcji, każda karta dopasowana najwyżej raz,
AP jako średnia obwiedni precision w 101 punktach recall.

Precision i recall dotyczą jednego progu pewności, a AP całej krzywej - do AP detektor
trzeba uruchomić z bardzo niskim progiem (np. 0.001), inaczej krzywa jest ucięta
i wynik zaniżony.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from cardvision.detection.base import Detection

IOU_THRESHOLDS = np.linspace(0.5, 0.95, 10)
RECALL_POINTS = np.linspace(0, 1, 101)


def _as_boxes(boxes) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float64)
    if boxes.size == 0:
        return boxes.reshape(0, 4)
    if boxes.ndim != 2 or boxes.shape[1] != 4:
        raise ValueError(f"Oczekiwano ramek [N, 4], kształt {boxes.shape}")
    if not (boxes[:, 2:] > boxes[:, :2]).all():
        raise ValueError("Pusta lub odwrócona ramka (wymagane x0 < x1 i y0 < y1)")
    return boxes


def iou_matrix(a, b) -> np.ndarray:
    """IoU każdej ramki z ``a`` z każdą z ``b`` (xyxy), kształt ``[len(a), len(b)]``."""
    a, b = _as_boxes(a), _as_boxes(b)
    top_left = np.maximum(a[:, None, :2], b[None, :, :2])
    bottom_right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (bottom_right - top_left).clip(min=0).prod(axis=2)
    area_a = (a[:, 2:] - a[:, :2]).prod(axis=1)
    area_b = (b[:, 2:] - b[:, :2]).prod(axis=1)
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def corner_error(corners, true) -> float:
    """Największe przesunięcie narożnika jako ułamek przekątnej karty, bez względu na numerację."""
    corners, true = np.asarray(corners, np.float64), np.asarray(true, np.float64)
    diagonal = max(np.linalg.norm(true[0] - true[2]), np.linalg.norm(true[1] - true[3]))
    orders = [np.roll(c, i, axis=0) for c in (corners, corners[::-1]) for i in range(4)]
    return float(min(np.linalg.norm(c - true, axis=1).max() for c in orders) / diagonal)


def match_detections(gt, boxes, scores, iou_threshold: float = 0.5) -> np.ndarray:
    """Dla każdej detekcji indeks dopasowanej karty z ``gt`` albo -1 (fałszywa detekcja).

    Druga detekcja tej samej karty jest fałszywa. Kolejność wyniku jak w ``boxes``.
    """
    scores = np.asarray(scores, dtype=np.float64)
    ious = iou_matrix(boxes, gt)
    if scores.shape != (len(ious),):
        raise ValueError(f"Liczba ramek {len(ious)}, kształt pewności {scores.shape}")
    matched = np.full(len(ious), -1, dtype=np.int64)
    if ious.shape[1] == 0:
        return matched
    free = np.ones(ious.shape[1], dtype=bool)
    for i in np.argsort(-scores, kind="stable"):
        candidates = np.where(free, ious[i], -1.0)
        j = int(candidates.argmax())
        if candidates[j] >= iou_threshold:
            matched[i] = j
            free[j] = False
    return matched


def average_precision(is_tp, scores, n_gt: int) -> float:
    """AP z detekcji zebranych ze wszystkich obrazów."""
    if n_gt < 1:
        raise ValueError("AP nie jest określone bez kart w prawdzie")
    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    tp = np.asarray(is_tp, dtype=bool)[order].cumsum()
    recall = tp / n_gt
    precision = tp / np.arange(1, len(tp) + 1)
    # obwiednia: najlepsza precision przy recall nie mniejszym niż dany; 0 powyżej maksimum
    envelope = np.append(np.maximum.accumulate(precision[::-1])[::-1], 0.0)
    return float(envelope[np.searchsorted(recall, RECALL_POINTS)].mean())


@dataclass(frozen=True)
class ImageResult:
    """Prawda i detekcje jednego obrazu, ramki xyxy w pikselach."""

    gt: np.ndarray
    boxes: np.ndarray
    scores: np.ndarray

    @classmethod
    def from_detections(cls, gt, detections: Iterable[Detection]) -> ImageResult:
        detections = list(detections)
        return cls(_as_boxes(gt), _as_boxes([d.bbox for d in detections]),
                   np.array([d.det_confidence for d in detections], dtype=np.float64))


def precision_recall(images: Sequence[ImageResult], conf: float = 0.0,
                     iou_threshold: float = 0.5) -> dict[str, float]:
    """Precision, recall i F1 dla detekcji o pewności >= ``conf``; mianownik 0 daje wynik 0."""
    tp = n_pred = n_gt = 0
    for im in images:
        keep = np.asarray(im.scores) >= conf
        matched = match_detections(im.gt, _as_boxes(im.boxes)[keep], np.asarray(im.scores)[keep],
                                   iou_threshold)
        tp += int((matched >= 0).sum())
        n_pred += len(matched)
        n_gt += len(im.gt)
    return {
        "precision": tp / n_pred if n_pred else 0.0,
        "recall": tp / n_gt if n_gt else 0.0,
        "f1": 2 * tp / (n_pred + n_gt) if n_pred + n_gt else 0.0,
        "tp": tp, "fp": n_pred - tp, "fn": n_gt - tp,
    }


def mean_average_precision(images: Sequence[ImageResult],
                           iou_thresholds: Iterable[float] = IOU_THRESHOLDS) -> dict[float, float]:
    """AP dla każdego progu IoU; średnia wartości to mAP50-95."""
    n_gt = sum(len(im.gt) for im in images)
    scores = np.concatenate([im.scores for im in images]) if images else np.array([])
    out = {}
    for t in iou_thresholds:
        tp = [match_detections(im.gt, im.boxes, im.scores, t) >= 0 for im in images]
        out[round(float(t), 2)] = average_precision(np.concatenate(tp) if tp else [], scores, n_gt)
    return out


def detection_summary(images: Sequence[ImageResult], conf: float = 0.25) -> dict[str, float]:
    """Metryki z sekcji 10.1 w jednym słowniku (do ``summary.json``), P/R/F1 przy IoU 0,5."""
    ap = mean_average_precision(images)
    return {"images": len(images), "conf": conf, **precision_recall(images, conf),
            "mAP50": ap[0.5], "mAP50-95": float(np.mean(list(ap.values())))}
