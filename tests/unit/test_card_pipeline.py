import json

import cv2
import numpy as np
import pytest

from cardvision.classification.base import CardClassifier
from cardvision.detection.base import CardDetector, Detection
from cardvision.labels import card_to_index
from cardvision.pipeline.card_pipeline import CardPipeline, PipelineConfig

QUAD = cv2.boxPoints(((150, 150), (100, 140), 20))
BBOX = (*QUAD.min(axis=0), *QUAD.max(axis=0))


class FakeDetector(CardDetector):
    def __init__(self, *detections):
        self.detections = detections

    def _detect(self, image):
        return list(self.detections)


class FakeClassifier(CardClassifier):
    """Zwraca kolejno zadane karty i zapamiętuje wsady."""

    def __init__(self, *cards):
        self.cards = cards
        self.batches = []

    def _predict(self, images):
        self.batches.append(images)
        probs = np.zeros((len(images), 52), np.float32)
        for row, card in zip(probs, self.cards):
            row[card_to_index(card)] = 0.75
            row[card_to_index("2C")] = 0.25
        return probs


def _image():
    image = np.full((300, 400, 3), 40, np.uint8)
    cv2.fillConvexPoly(image, np.int32(QUAD), (235, 235, 235))
    return image


def test_results_match_detections():
    detector = FakeDetector(Detection((300, 100, 380, 220), 0.6), Detection(BBOX, 0.9))
    classifier = FakeClassifier("AS", "10H")
    result = CardPipeline(detector, classifier, PipelineConfig(top_k=2)).process(_image(), "a.jpg")

    assert len(classifier.batches) == 1     # wszystkie karty w jednym wsadzie
    assert all(c.shape == (224, 160, 3) for c in classifier.batches[0])
    assert [c.card for c in result.cards] == ["AS", "10H"]
    assert [c.det_confidence for c in result.cards] == [0.9, 0.6]
    assert result.cards[0].top_k == (("AS", 0.75), ("2C", 0.25))
    # karta w ramce jest prostowana, jednolite tło daje crop awaryjny
    assert [c.rectified for c in result.cards] == [True, False]
    assert result.image_size == (400, 300) and result.source == "a.jpg"
    assert list(result.times_ms) == ["detekcja", "prostowanie", "jakość", "klasyfikacja"]
    json.loads(result.to_json())


def test_rectification_can_be_disabled():
    detector = FakeDetector(Detection(BBOX, 0.9, corners=QUAD))
    on = CardPipeline(detector, FakeClassifier("AS")).process(_image())
    off = CardPipeline(detector, FakeClassifier("AS"),
                       PipelineConfig(rectify_enabled=False)).process(_image())
    assert on.cards[0].rectified and on.cards[0].corners is not None
    assert not off.cards[0].rectified and off.cards[0].corners is None


def test_no_cards():
    classifier = FakeClassifier()
    result = CardPipeline(FakeDetector(), classifier).process(_image())
    assert result.cards == () and classifier.batches == []


def test_bad_top_k():
    with pytest.raises(ValueError):
        PipelineConfig(top_k=0)
