import numpy as np
import pytest

from cardvision.evaluation.metrics_e2e import card_outcome, e2e_summary, latency_summary
from cardvision.evaluation.pipeline_eval import match_cards
from cardvision.pipeline.result import CardResult, FrameResult


def _card(x, card, status="pewna", det=0.9, height=10):
    return CardResult((x, 0, x + 10, height), det, ((card, 0.8),), rectified=True, status=status)


def _rows(cards, truth):
    gt = np.array([[20 * i, 0, 20 * i + 10, 10] for i in range(len(truth))], float).reshape(-1, 4)
    return list(match_cards(FrameResult((200, 100), cards, source="a.jpg"), gt, truth))


def test_each_outcome():
    rows = _rows([
        _card(0, "AS"),
        _card(20, "KH"),                    # zła klasa powyżej progu
        _card(40, "2C", "niepewna"),        # dobra klasa, ale odrzucona
        _card(60, "3C", "niepewna"),        # zła klasa, odrzucona
        _card(150, "4C"),                   # fałszywa, przyjęta
        _card(170, "5C", "niepewna"),       # fałszywa, odrzucona
    ], ["AS", "QH", "2C", "5D", "6D"])
    s = e2e_summary(rows)
    assert (s["cards"], s["correct"], s["wrong"], s["rejected"], s["missed"]) == (5, 1, 1, 2, 1)
    assert s["accuracy"] == pytest.approx(0.2)
    assert (s["wrong_share"], s["rejected_share"], s["missed_share"]) \
        == pytest.approx((0.2, 0.4, 0.2))
    assert (s["false"], s["false_accepted"]) == (2, 1)
    assert s["false_share"] == pytest.approx(2 / 6)
    low, high = s["accuracy_ci95"]
    assert low < 0.2 < high


def test_without_threshold_every_found_card_is_accepted():
    s = e2e_summary(_rows([_card(0, "AS", "nieoceniona"), _card(20, "KH", "nieoceniona")],
                          ["AS", "QH"]))
    assert (s["correct"], s["wrong"], s["rejected"]) == (1, 1, 0)


def test_second_detection_of_a_card_is_false():
    s = e2e_summary(_rows([_card(0, "AS"), _card(0, "AS", det=0.5, height=9)], ["AS"]))
    assert (s["accuracy"], s["false"], s["false_share"]) == (1.0, 1, 0.5)


def test_no_detections():
    s = e2e_summary(_rows([], ["AS", "QH"]))
    assert (s["accuracy"], s["missed_share"], s["false_share"]) == (0.0, 1.0, None)


def test_no_cards():
    s = e2e_summary(_rows([_card(0, "AS")], []))
    assert s["accuracy"] is None and s["accuracy_ci95"] is None
    assert (s["false"], s["false_share"]) == (1, 1.0)
    assert e2e_summary([])["false_share"] is None


def test_false_detection_has_no_outcome():
    row, = _rows([_card(0, "AS")], [])
    with pytest.raises(ValueError):
        card_outcome(row)


def test_latency_skips_first_image():
    frames = [FrameResult((10, 10), times_ms={"a": t, "b": 1}) for t in (1000, 0, 10, 20)]
    s = latency_summary(frames)
    assert s["a"] == pytest.approx({"median": 10, "p95": 19})
    assert s["razem"] == pytest.approx({"median": 11, "p95": 20})
    assert latency_summary(frames[:1])["a"]["median"] == 1000
    assert latency_summary([]) == {}
