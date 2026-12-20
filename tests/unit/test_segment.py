import cv2
import numpy as np

from cardvision.detection.base import Detection
from cardvision.geometry.corners import find_corners, order_corners
from cardvision.geometry.segment import add_contour


def _scene(*quads):
    image = np.full((400, 500, 3), 40, np.uint8)
    for quad in quads:
        cv2.fillConvexPoly(image, np.int32(quad), (235, 235, 235))
    return image


def _bbox(quad):
    q = np.asarray(quad, float)
    return (*q.min(axis=0), *q.max(axis=0))


def test_contour_of_rotated_card():
    quad = cv2.boxPoints(((250, 200), (100, 140), 30))
    det = add_contour(_scene(quad), Detection(_bbox(quad), 0.9))
    found = find_corners(det.contour)
    assert np.abs(found.corners - order_corners(quad)).max() < 4
    assert det.bbox == Detection(_bbox(quad), 0.9).bbox and det.det_confidence == 0.9


def test_touching_card_is_not_merged():
    # jasny obszar wychodzi poza ramkę lewej karty
    left, right = [(100, 100), (200, 100), (200, 240), (100, 240)], \
                  [(200, 100), (300, 100), (300, 240), (200, 240)]
    det = add_contour(_scene(left, right), Detection(_bbox(left), 0.9))
    if det.contour is not None:
        assert det.contour[:, 0].max() <= 206


def test_no_contour_on_uniform_image():
    det = Detection((100, 100, 200, 240), 0.9)
    assert add_contour(_scene(), det).contour is None


def test_contour_not_matching_box_is_rejected():
    small = [(110, 110), (160, 110), (160, 180), (110, 180)]
    assert add_contour(_scene(small), Detection((100, 100, 200, 240), 0.9)).contour is None
