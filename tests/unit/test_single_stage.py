import numpy as np
import pandas as pd
import pytest

from cardvision.detection.yolo import YoloConfig
from cardvision.evaluation.metrics_e2e import e2e_summary
from cardvision.evaluation.single_stage import (choose_system, data_explain_gap, paired_comparison,
                                                to_cards, without_threshold)
from cardvision.labels import card_to_index
from cardvision.pipeline.result import CardStatus

CONFIG = YoloConfig("brak.pt")


def _cards(boxes, scores, names, threshold=None):
    return to_cards(np.array(boxes, float).reshape(-1, 4), np.array(scores),
                    np.array([card_to_index(n) for n in names]), (100, 100), CONFIG, threshold)


def test_second_name_of_the_same_card_is_dropped():
    cards = _cards([[0, 0, 40, 60], [1, 0, 41, 60], [50, 0, 90, 60]], [0.6, 0.9, 0.8], ["5S", "6S", "KH"])
    assert [c.card for c in cards] == ["6S", "KH"]
    assert all(c.status is CardStatus.NOT_ASSESSED for c in cards)


def test_overlapping_cards_stay():
    # IoU ok. 0,6 - tak mocno mogą nachodzić na siebie dwie różne karty
    assert len(_cards([[0, 0, 40, 60], [10, 0, 50, 60]], [0.9, 0.8], ["5S", "6S"])) == 2


def test_threshold_and_box_clipping():
    cards = _cards([[-5, 0, 40, 60], [50, 0, 120, 60]], [0.7, 0.4], ["5S", "KH"], threshold=0.7)
    assert [c.status for c in cards] == [CardStatus.CERTAIN, CardStatus.UNCERTAIN]
    assert cards[0].bbox[0] == 0 and cards[1].bbox[2] == 100
    assert _cards([], [], []) == ()


def test_paired_comparison():
    r = paired_comparison([1, 1, 1, 1, 1, 1, 0, 1], [0, 0, 0, 0, 0, 0, 0, 1])
    assert (r["both"], r["only_first"], r["only_second"], r["neither"]) == (1, 6, 0, 1)
    assert r["p_value"] == pytest.approx(2 * 0.5 ** 6)
    assert paired_comparison([1, 0], [1, 0])["p_value"] == 1.0
    with pytest.raises(ValueError):
        paired_comparison([1], [1, 0])


def test_rule_prefers_accuracy_only_when_significant():
    accuracy, cpu = {"a": 0.95, "b": 0.94}, {"a": 60.0, "b": 30.0}
    assert choose_system(accuracy, 0.01, cpu) == "a"
    assert choose_system(accuracy, 0.05, cpu) == "b"


def test_without_threshold_accepts_found_cards_only():
    rows = pd.DataFrame([{"true": "5S", "pred": "5S", "status": "niepewna"},
                         {"true": "KH", "pred": None, "status": None}])
    out = without_threshold(rows).astype(object)
    s = e2e_summary(out.where(out.notna(), None).to_dict("records"))
    assert (s["correct"], s["rejected"], s["missed"]) == (1, 0, 1)


def test_data_explain_gap():
    a = {"current": 0.4, "retrained": 0.8, "one_stage": 0.9}
    assert data_explain_gap(a, 0.01)
    assert not data_explain_gap(a, 0.05)
    assert not data_explain_gap({**a, "one_stage": 0.91}, 0.01)
    assert not data_explain_gap({**a, "retrained": 0.3, "one_stage": 0.3}, 0.01)
