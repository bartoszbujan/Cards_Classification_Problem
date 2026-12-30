import numpy as np
import pandas as pd
import pytest

from cardvision.detection.base import Detection
from cardvision.evaluation.detector_comparison import classic_is_enough, match_rows, summarize


def _det(x, conf=0.9):
    return Detection((x, 0, x + 10, 10), conf)


def test_match_and_summary():
    gt = np.array([[0, 0, 10, 10], [20, 0, 30, 10], [40, 0, 50, 10]], float)
    rows = match_rows(gt, ["AS", "KH", "2C"], [_det(0), _det(20), _det(80), _det(1, 0.5)])
    assert [(r["card"], r["found"]) for r in rows] == [
        ("AS", True), ("KH", True), ("2C", False), (None, False), (None, False)]
    s = summarize(pd.DataFrame(rows).assign(g="a"), ["g"]).iloc[0]
    assert (s["cards"], s["found"], s["false"]) == (3, 2, 2)
    assert s["recall"] == pytest.approx(2 / 3) and s["precision"] == 0.5
    assert s["f1"] == pytest.approx(4 / 7)
    assert s["recall_low"] < 2 / 3 < s["recall_high"]


def test_summary_without_detections_and_without_cards():
    rows = pd.DataFrame([*match_rows(np.array([[0, 0, 10, 10.0]]), ["AS"], [])]).assign(g="a")
    s = summarize(rows, ["g"]).iloc[0]
    assert s["recall"] == 0 and s["precision"] is None or np.isnan(s["precision"])
    false = pd.DataFrame(match_rows(np.zeros((0, 4)), [], [_det(0)])).assign(g="b")
    assert summarize(false, ["g"]).iloc[0]["precision"] == 0


@pytest.mark.parametrize("recall, precision, found, enough", [
    (0.95, 0.95, 50, True), (0.94, 1.0, 50, False), (1.0, 0.9, 50, False), (0.0, None, 0, False)])
def test_rule(recall, precision, found, enough):
    learned = pd.Series({"recall": 1.0, "precision": 1.0, "found": 52})
    classic = pd.Series({"recall": recall, "precision": precision, "found": found})
    assert classic_is_enough(classic, learned) is enough
