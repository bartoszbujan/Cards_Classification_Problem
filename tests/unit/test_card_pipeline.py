import json

import cv2
import numpy as np
import pytest

from cardvision.classification.base import CardClassifier
from cardvision.detection.base import CardDetector, Detection
from cardvision.labels import card_to_index
from cardvision.pipeline.card_pipeline import CardPipeline, DecisionConfig, PipelineConfig
from cardvision.pipeline.result import CardStatus
from cardvision.pipeline.checks import (WARN_EDGE, WARN_NO_CARDS, WARN_OVERLAP,
                                        WARN_UNCERTAIN)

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


@pytest.mark.parametrize("measure, threshold, status", [
    ("margin", 0.5, CardStatus.CERTAIN),      # równo z progiem - jak przy wyborze progu
    ("margin", 0.51, CardStatus.UNCERTAIN),
    ("max", 0.75, CardStatus.CERTAIN),
    ("max", 0.76, CardStatus.UNCERTAIN)])
def test_decision(measure, threshold, status):
    config = PipelineConfig(decision=DecisionConfig(threshold, measure))
    card, = CardPipeline(FakeDetector(Detection(BBOX, 0.9)), FakeClassifier("AS"),
                         config).process(_image()).cards
    assert card.status is status and card.score == (0.5 if measure == "margin" else 0.75)
    if status is CardStatus.UNCERTAIN:
        assert card.recognized is None and WARN_UNCERTAIN in card.warnings
        assert card.hypotheses == (("AS", 0.75), ("2C", 0.25))
    else:
        assert card.recognized == "AS" and card.hypotheses == ()
        assert WARN_UNCERTAIN not in card.warnings


def test_no_decision_leaves_cards_not_assessed():
    card, = CardPipeline(FakeDetector(Detection(BBOX, 0.9)),
                         FakeClassifier("AS")).process(_image()).cards
    assert card.status is CardStatus.NOT_ASSESSED and card.score is None
    assert card.recognized == "AS"


def test_no_cards():
    classifier = FakeClassifier()
    result = CardPipeline(FakeDetector(), classifier).process(_image())
    assert result.cards == () and classifier.batches == []
    assert result.warnings == (WARN_NO_CARDS,)


def test_layout_warnings_do_not_change_status():
    shifted = np.float32(QUAD) + (30, 0)
    detector = FakeDetector(
        Detection(BBOX, 0.9, corners=QUAD),
        Detection((*shifted.min(axis=0), *shifted.max(axis=0)), 0.8, corners=shifted),
        Detection((330, 100, 400, 220), 0.7,
                  corners=[[335, 100], [400, 100], [400, 220], [335, 220]]))
    config = PipelineConfig(decision=DecisionConfig(0.5, "margin"))
    result = CardPipeline(detector, FakeClassifier("AS", "KS", "QS"), config).process(_image())
    assert result.warnings == ()
    assert [WARN_OVERLAP in c.warnings for c in result.cards] == [True, True, False]
    assert [WARN_EDGE in c.warnings for c in result.cards] == [False, False, True]
    assert all(c.status is CardStatus.CERTAIN for c in result.cards)


def test_bad_top_k():
    with pytest.raises(ValueError):
        PipelineConfig(top_k=0)
    with pytest.raises(ValueError, match="hipotezy"):
        PipelineConfig(top_k=1, decision=DecisionConfig(0.9))
