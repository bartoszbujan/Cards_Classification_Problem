"""Metryki detekcji na przykładzie policzonym ręcznie.

Obraz 1: karty A = (0,0,10,10), B = (20,0,30,10); obraz 2: karta C = (0,0,10,10).

    pewność  obraz  ramka            wynik przy IoU 0,5
    0,9      1      dokładnie A      TP
    0,8      1      A, IoU 0,8       FP - karta A już dopasowana
    0,7      2      obok C, IoU 0    FP
    0,6      1      B, IoU 0,62      TP (do progu 0,60 włącznie)

- P = 2/4, R = 2/3, F1 = 4/7
- krzywa: recall 1/3, 1/3, 1/3, 2/3; precision 1, 1/2, 1/3, 1/2
- obwiednia: 1 dla recall 0-0,33 (34 punkty), 1/2 dla 0,34-0,66 (33 punkty), dalej 0
  -> AP50 = (34 + 16,5) / 101 = 0,5
- od progu 0,65 ramka B przestaje pasować -> AP = 34 / 101
- mAP50-95 = (3 * 0,5 + 7 * 34/101) / 10
"""

import numpy as np
import pytest
from ultralytics.utils.metrics import _match_iou, ap_per_class

from cardvision.detection.base import Detection
from cardvision.evaluation import metrics_det as m

IMAGES = [
    m.ImageResult(np.array([[0, 0, 10, 10], [20, 0, 30, 10]]),
                  np.array([[0, 0, 10, 10], [0, 0, 10, 8], [20, 0, 30, 6.2]]),
                  np.array([0.9, 0.8, 0.6])),
    m.ImageResult(np.array([[0, 0, 10, 10]]), np.array([[50, 50, 60, 60]]), np.array([0.7])),
]


def test_iou_matrix():
    a = [[0, 0, 10, 10]]
    # ta sama; przesunięta o połowę: 50 / 150; ćwiartka wspólna: 25 / 175; styk bokiem; rozłączna
    b = [[0, 0, 10, 10], [5, 0, 15, 10], [5, 5, 15, 15], [10, 0, 20, 10], [30, 30, 40, 40]]
    assert m.iou_matrix(a, b)[0] == pytest.approx([1, 1 / 3, 1 / 7, 0, 0])
    assert m.iou_matrix(a, []).shape == (1, 0)


@pytest.mark.parametrize("boxes", [[[10, 0, 0, 10]], [[0, 0, 10]]])
def test_invalid_boxes(boxes):
    with pytest.raises(ValueError):
        m.iou_matrix(boxes, boxes)


def test_match_gives_card_to_most_confident():
    gt = [[0, 0, 10, 10]]
    boxes = [[0, 0, 10, 10], [0, 0, 10, 8]]
    # słabiej położona, ale pewniejsza detekcja zajmuje kartę
    assert m.match_detections(gt, boxes, [0.5, 0.9]).tolist() == [-1, 0]


def test_match_picks_best_free_card():
    gt = [[0, 0, 10, 10], [2, 0, 12, 10]]
    assert m.match_detections(gt, [[2, 0, 12, 10], [2, 0, 12, 10]], [0.9, 0.8]).tolist() == [1, 0]


def test_match_threshold_is_inclusive():
    gt, box = [[0, 0, 10, 10]], [[0, 0, 10, 5]]
    assert m.match_detections(gt, box, [0.9], 0.5).tolist() == [0]
    assert m.match_detections(gt, box, [0.9], 0.51).tolist() == [-1]


def test_precision_recall_by_hand():
    r = m.precision_recall(IMAGES)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 2, 1)
    assert r["precision"] == pytest.approx(2 / 4)
    assert r["recall"] == pytest.approx(2 / 3)
    assert r["f1"] == pytest.approx(4 / 7)


def test_confidence_threshold():
    r = m.precision_recall(IMAGES, conf=0.75)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 2)


def test_map_by_hand():
    ap = m.mean_average_precision(IMAGES)
    assert list(ap) == [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    assert list(ap.values()) == pytest.approx([0.5] * 3 + [34 / 101] * 7)
    s = m.detection_summary(IMAGES)
    assert s["mAP50"] == pytest.approx(0.5)
    assert s["mAP50-95"] == pytest.approx((3 * 0.5 + 7 * 34 / 101) / 10)


def test_images_without_detections_or_cards():
    gt = [[0, 0, 10, 10]]
    missed = m.ImageResult.from_detections(gt, [])
    background = m.ImageResult.from_detections([], [Detection((0, 0, 5, 5), 0.4)])
    r = m.precision_recall([missed, background])
    assert (r["tp"], r["fp"], r["fn"]) == (0, 1, 1)
    assert r["precision"] == r["recall"] == r["f1"] == 0.0
    assert m.mean_average_precision([missed])[0.5] == 0.0
    with pytest.raises(ValueError):
        m.mean_average_precision([background])


def test_perfect_detections():
    gt = [[0, 0, 10, 10], [20, 0, 30, 10]]
    images = [m.ImageResult.from_detections(gt, [Detection(tuple(b), 0.9) for b in gt])]
    s = m.detection_summary(images)
    assert s["precision"] == s["recall"] == s["mAP50"] == s["mAP50-95"] == 1.0


@pytest.mark.parametrize("seed", range(5))
def test_ap_agrees_with_ultralytics(seed):
    rng = np.random.default_rng(seed)
    images, tps = [], []
    for _ in range(30):
        xy = rng.uniform(0, 300, (rng.integers(1, 8), 2))
        gt = np.hstack([xy, xy + rng.uniform(40, 120, xy.shape)])
        near = gt + rng.normal(0, 6, gt.shape)
        xy = rng.uniform(0, 300, (3, 2))
        boxes = np.vstack([near, gt[:1], np.hstack([xy, xy + 60])])
        scores = rng.uniform(0.01, 1, len(boxes))
        images.append(m.ImageResult(gt, boxes, scores))
        order = np.argsort(-scores)
        tp = np.zeros((len(boxes), 10), dtype=bool)
        tp[order] = _match_iou(m.iou_matrix(gt, boxes[order]), m.IOU_THRESHOLDS)
        tps.append(tp)
    conf = np.concatenate([im.scores for im in images])
    n_gt = sum(len(im.gt) for im in images)
    expected = ap_per_class(np.concatenate(tps), conf, np.zeros(len(conf)), np.zeros(n_gt))[5][0]
    assert list(m.mean_average_precision(images).values()) == pytest.approx(expected, abs=1e-9)


def test_corner_error_ignores_numbering():
    card = np.array([[0, 0], [30, 0], [30, 40], [0, 40]], float)
    assert m.corner_error(np.roll(card, 2, axis=0), card) == 0
    assert m.corner_error(card[::-1], card) == 0
    moved = card.copy()
    moved[1] += (0, 5)
    assert m.corner_error(moved, card) == pytest.approx(0.1)   # 5 px przy przekątnej 50
