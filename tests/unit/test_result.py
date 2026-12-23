import json

import numpy as np
import pytest

from cardvision.pipeline.result import CardResult, CardStatus, FrameResult


def _card(**kwargs):
    args = dict(bbox=(10, 20, 50, 80), det_confidence=0.9,
                top_k=(("AS", 0.75), ("AC", 0.25)), rectified=True)
    return CardResult(**{**args, **kwargs})


def test_card_and_confidence_come_from_top_k():
    card = _card()
    assert (card.card, card.confidence) == ("AS", 0.75)
    assert card.status is CardStatus.NOT_ASSESSED


def test_frame_json_round_trip_with_numpy_values():
    card = _card(
        bbox=np.array([10, 20, 50, 80], np.float32),
        det_confidence=np.float32(0.5),
        top_k=[("10H", np.float32(0.75)), ("9H", np.float32(0.25))],
        rectified=np.bool_(True),
        corners=np.array([[10, 20], [50, 20], [50, 80], [10, 80]], np.float32),
        status="niepewna",
        score=np.float32(0.5),
        warnings=["obraz nieostry"],
    )
    frame = FrameResult((np.int64(200), np.int64(100)), [card],
                        {"detekcja": np.float64(20), "klasyfikacja": 5}, ["uwaga"], "zdjęcie.jpg")
    assert json.loads(frame.to_json()) == {
        "source": "zdjęcie.jpg",
        "image_size": [200, 100],
        "cards": [{
            "card": None,
            "confidence": 0.75,
            "status": "niepewna",
            "score": 0.5,
            "top_k": [{"card": "10H", "confidence": 0.75}, {"card": "9H", "confidence": 0.25}],
            "bbox": [10, 20, 50, 80],
            "det_confidence": 0.5,
            "rectified": True,
            "corners": [[10, 20], [50, 20], [50, 80], [10, 80]],
            "warnings": ["obraz nieostry"],
        }],
        "times_ms": {"detekcja": 20, "klasyfikacja": 5},
        "total_ms": 25,
        "warnings": ["uwaga"],
    }
    assert "zdjęcie" in frame.to_json()


def test_frame_without_cards():
    data = json.loads(FrameResult((200, 100)).to_json())
    assert data["cards"] == [] and data["total_ms"] == 0 and data["source"] is None


@pytest.mark.parametrize("kwargs", [
    {"bbox": (0, 0, 0, 10)},
    {"bbox": (0, 0, 10)},
    {"bbox": (0, 0, float("inf"), 10)},
    {"det_confidence": 1.1},
    {"top_k": ()},
    {"top_k": (("1X", 0.5),)},
    {"top_k": (("AS", float("nan")),)},
    {"top_k": (("AS", 0.2), ("AC", 0.8))},
    {"corners": np.zeros((3, 2))},
    {"corners": np.full((4, 2), np.nan)},
    {"status": "inna"},
    {"score": 1.5},
])
def test_card_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        _card(**kwargs)


@pytest.mark.parametrize("kwargs", [
    {"image_size": (0, 100)},
    {"image_size": (200, 100, 3)},
    {"image_size": (200, 100), "times_ms": {"detekcja": -1}},
    {"image_size": (200, 100), "times_ms": {"detekcja": float("nan")}},
])
def test_frame_rejects_bad_values(kwargs):
    with pytest.raises(ValueError):
        FrameResult(**kwargs)
