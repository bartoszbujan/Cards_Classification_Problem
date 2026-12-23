import json

import numpy as np
import pytest

from cardvision.evaluation.pipeline_eval import (load_annotated, match_cards, median_times,
                                                 pipeline_summary)
from cardvision.pipeline.result import CardResult, FrameResult


def _card(bbox, card, det=0.9, **kwargs):
    return CardResult(bbox, det, ((card, 0.8),), rectified=True, **kwargs)


def test_matching_and_summary():
    gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]], float)
    result = FrameResult((100, 100), [
        _card((0, 0, 10, 10), "AS"),        # poprawna
        _card((20, 0, 30, 10), "KH"),       # zła klasa
        _card((0, 0, 10, 9), "AS", 0.5),    # druga detekcja tej samej karty
    ], source="a.jpg")
    rows = list(match_cards(result, gt, ["AS", "QH", "2C"]))
    assert [(r["true"], r["pred"]) for r in rows] == [
        ("AS", "AS"), ("QH", "KH"), ("2C", None), (None, "AS")]

    s = pipeline_summary(rows)
    assert (s["cards"], s["detections"], s["found"], s["correct"], s["false_detections"]) \
        == (3, 3, 2, 1, 1)
    assert s["detection_recall"] == pytest.approx(2 / 3)
    assert s["card_accuracy"] == 0.5
    assert s["recall"] == s["precision"] == pytest.approx(1 / 3)
    assert s["certain"] is None and s["certain_coverage"] is None


def test_summary_of_certain_cards():
    gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10], [60, 0, 70, 10]], float)
    result = FrameResult((100, 100), [
        _card((0, 0, 10, 10), "AS", status="pewna", score=0.95),
        _card((20, 0, 30, 10), "KH", status="pewna", score=0.92),       # zła klasa
        _card((40, 0, 50, 10), "2C", status="niepewna", score=0.4),
        _card((80, 50, 90, 60), "3C", status="pewna", score=0.99),      # fałszywa detekcja
    ], source="a.jpg")
    s = pipeline_summary(match_cards(result, gt, ["AS", "QH", "2C", "5D"]))
    assert (s["certain"], s["certain_correct"], s["certain_errors"],
            s["certain_false_detections"]) == (3, 1, 1, 1)
    assert s["certain_coverage"] == pytest.approx(2 / 3)
    assert s["certain_precision"] == pytest.approx(1 / 3)


def test_image_without_cards():
    rows = list(match_cards(FrameResult((10, 10)), np.zeros((0, 4)), []))
    assert rows == [] and pipeline_summary(rows)["recall"] is None


def test_median_skips_first_image():
    frames = [FrameResult((10, 10), times_ms={"a": t, "b": 1}) for t in (1000, 2, 4, 6)]
    assert median_times(frames) == {"a": 4, "b": 1, "razem": 5}
    assert median_times(frames[:1])["a"] == 1000
    assert median_times([]) == {}


def test_load_annotated(tmp_path):
    (tmp_path / "test" / "labels").mkdir(parents=True)
    (tmp_path / "data.yaml").write_text("names: ['10 of clubs', 'ace of spades']", encoding="utf-8")
    (tmp_path / "test" / "labels" / "a.txt").write_text("1 0.5 0.5 0.2 0.4\n", encoding="utf-8")
    split = {"root": str(tmp_path), "splits": {"val": [{"file": "test/images/a.jpg"}]}}
    (tmp_path / "s.json").write_text(json.dumps(split), encoding="utf-8")
    sample, = load_annotated(tmp_path / "s.json", "val")
    assert sample.cards == ("AS",)
    np.testing.assert_allclose(sample.boxes_xyxy(200, 100), [[80, 30, 120, 70]])
    with pytest.raises(ValueError, match="podziału"):
        load_annotated(tmp_path / "s.json", "test")
