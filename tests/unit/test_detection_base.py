import numpy as np
import pytest

from cardvision.detection.base import CardDetector, Detection


class FixedDetector(CardDetector):
    """Atrapa zwracająca z góry zadane wyniki, w podanej kolejności."""

    name = "fixed"

    def __init__(self, detections):
        self.detections = detections

    def _detect(self, image):
        return list(self.detections)


def _image(h=100, w=200):
    return np.zeros((h, w, 3), np.uint8)


def test_detection_basic_fields():
    d = Detection((10, 20, 50, 80), 0.9)
    assert d.bbox == (10.0, 20.0, 50.0, 80.0)
    assert (d.width, d.height, d.area) == (40, 60, 2400)
    assert d.corners is None and d.contour is None


def test_detection_accepts_numpy_values():
    d = Detection(tuple(np.array([1, 2, 3, 4], np.int32)), np.float32(0.5))
    assert all(type(v) is float for v in d.bbox)
    assert type(d.det_confidence) is float


def test_detection_corners_and_contour():
    corners = [[0, 0], [10, 0], [10, 14], [0, 14]]
    contour = np.array(corners, np.int32).reshape(-1, 1, 2)   # format z cv2.findContours
    d = Detection((0, 0, 10, 14), 1.0, corners=corners, contour=contour)
    assert d.corners.shape == (4, 2) and d.corners.dtype == np.float64
    assert d.contour.shape == (4, 2)


@pytest.mark.parametrize("bbox", [(0, 0, 0, 10), (10, 0, 5, 10), (0, 10, 10, 10), (0, 0, 1)])
def test_detection_rejects_bad_bbox(bbox):
    with pytest.raises(ValueError):
        Detection(bbox, 0.5)


@pytest.mark.parametrize("conf", [-0.01, 1.01, float("nan")])
def test_detection_rejects_bad_confidence(conf):
    with pytest.raises(ValueError):
        Detection((0, 0, 1, 1), conf)


@pytest.mark.parametrize("corners", [[[0, 0], [1, 0], [1, 1]], np.zeros((4, 3)), np.zeros(8)])
def test_detection_rejects_bad_corners(corners):
    with pytest.raises(ValueError):
        Detection((0, 0, 1, 1), 0.5, corners=corners)


def test_detection_is_immutable():
    d = Detection((0, 0, 1, 1), 0.5)
    with pytest.raises(AttributeError):
        d.det_confidence = 0.1


def test_detect_sorts_by_confidence():
    dets = [Detection((0, 0, 1, 1), c) for c in (0.3, 0.9, 0.1, 0.6)]
    out = FixedDetector(dets).detect(_image())
    assert [d.det_confidence for d in out] == [0.9, 0.6, 0.3, 0.1]


def test_detect_empty_result():
    assert FixedDetector([]).detect(_image()) == []


@pytest.mark.parametrize(
    "image",
    [np.zeros((10, 10), np.uint8), np.zeros((10, 10, 4), np.uint8), np.zeros((10, 10, 3), np.float32)],
)
def test_detect_rejects_wrong_input(image):
    with pytest.raises(ValueError):
        FixedDetector([]).detect(image)


def test_card_detector_is_abstract():
    with pytest.raises(TypeError):
        CardDetector()
