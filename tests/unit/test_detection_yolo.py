from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from cardvision.detection.base import CardDetector, Detection
from cardvision.detection.contour import ContourDetector
from cardvision.detection.postprocess import iou
from cardvision.detection.yolo import YoloConfig, YoloDetector, to_detections

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG = YoloConfig.from_yaml(REPO_ROOT / "configs" / "detector" / "yolo.yaml")
VAL_DIR = REPO_ROOT / "data" / "processed" / "detection"

# wagi i dane nie są w repozytorium
needs_weights = pytest.mark.skipif(not CONFIG.weights_path.is_file(), reason="brak wag detektora")
needs_data = pytest.mark.skipif(not (VAL_DIR / "images" / "val").is_dir(), reason="brak danych")


@pytest.fixture(scope="module")
def detector():
    return YoloDetector(replace(CONFIG, device="cpu"))


def load_val(index=0):
    path = sorted((VAL_DIR / "images" / "val").iterdir())[index]
    # imdecode, bo imread nie czyta ścieżek z polskimi znakami
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    h, w = image.shape[:2]
    boxes = []
    for line in (VAL_DIR / "labels" / "val" / f"{path.stem}.txt").read_text().splitlines():
        cx, cy, bw, bh = map(float, line.split()[1:])
        boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return image, boxes


def matches(dets, boxes, threshold=0.7):
    return len(dets) == len(boxes) and all(
        max(iou(d.bbox, b) for d in dets) > threshold for b in boxes)


def test_to_detections_clips_and_drops_empty():
    boxes = np.array([[-5, 10, 50, 120], [200, 10, 250, 40]], np.float32)
    dets = to_detections(boxes, np.array([0.9, 0.8], np.float32), width=100, height=100)
    assert [d.bbox for d in dets] == [(0, 10, 50, 100)]


@pytest.mark.parametrize("cfg", [
    {"weights": "x.pt", "conf": 1.5},
    {"weights": "x.pt", "imgsz": 0},
])
def test_config_rejects_invalid(cfg):
    with pytest.raises(ValueError):
        YoloConfig.from_dict(cfg)


def test_config_rejects_unknown_key():
    with pytest.raises(TypeError):
        YoloConfig.from_dict({"weights": "x.pt", "confidence": 0.5})


def test_missing_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        YoloDetector(YoloConfig(weights=str(tmp_path / "brak.pt")))


@needs_weights
def test_blank_image_gives_empty_list(detector):
    assert detector.detect(np.full((480, 640, 3), 40, np.uint8)) == []


@needs_weights
@needs_data
def test_same_contract_as_contour(detector):
    image, boxes = load_val()
    for det in (detector, ContourDetector()):
        assert isinstance(det, CardDetector)
        result = det.detect(image)
        assert isinstance(result, list)
        assert all(isinstance(d, Detection) for d in result)
        conf = [d.det_confidence for d in result]
        assert conf == sorted(conf, reverse=True)
    assert matches(detector.detect(image), boxes)


@needs_weights
@needs_data
def test_boxes_in_original_coordinates(detector):
    # obraz niekwadratowy i większy od imgsz: ramki muszą wrócić z letterboxa
    image, boxes = load_val()
    h, w = image.shape[:2]
    big = cv2.copyMakeBorder(cv2.resize(image, (2 * w, 2 * h)), 0, 0, 300, 100,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    shifted = [(2 * x0 + 300, 2 * y0, 2 * x1 + 300, 2 * y1) for x0, y0, x1, y1 in boxes]
    assert matches(detector.detect(big), shifted)


BOX = np.array([[10, 10, 60, 90]], np.float32)
QUAD = np.array([[[20, 10], [60, 20], [50, 90], [10, 80]]], np.float32)


def test_to_detections_keeps_reliable_corners():
    det, = to_detections(BOX, np.array([0.9]), 100, 100, QUAD)
    np.testing.assert_allclose(det.corners, QUAD[0])


@pytest.mark.parametrize("corners", [
    QUAD[:, [0, 2, 1, 3]],     # boki się przecinają
    QUAD * 0.5,                # inne miejsce niż ramka
])
def test_to_detections_drops_unreliable_corners(corners):
    det, = to_detections(BOX, np.array([0.9]), 100, 100, corners)
    assert det.corners is None
