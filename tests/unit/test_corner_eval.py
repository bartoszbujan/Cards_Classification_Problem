import numpy as np
import pytest

from cardvision.evaluation import corner_eval as ce
from cardvision.pipeline.result import CardResult

CARD = np.array([[0, 0], [60, 0], [60, 80], [0, 80]], np.float64)   # przekątna 100


def _card(corners, bbox=None):
    c = np.asarray(corners, np.float64)
    return CardResult(bbox=bbox or (*c.min(axis=0), *c.max(axis=0)), det_confidence=0.9,
                      top_k=(("AS", 1.0),), rectified=True, corners=c)


def test_rows_mark_missing_card_and_false_detection():
    true = np.array([CARD, CARD + 500])
    rows, false = ce.corner_rows([_card(CARD + [3, 0]), _card(CARD + 1000)], true, [1.0, 0.4])
    assert false == 1
    assert rows[0] == {"covered": False, "error": pytest.approx(0.03), "card": 0}
    assert rows[1] == {"covered": True, "error": None, "card": None}


def test_summary_counts_cards_without_corners_as_found():
    rows = [{"covered": False, "error": e} for e in (0.01, 0.03, np.inf, None)]
    whole = ce.corner_summary(rows)["whole"]
    assert whole == {"cards": 4, "found": 3, "with_corners": 2, "below_2%": 1, "below_5%": 2,
                     "median_error": pytest.approx(0.02)}
    assert ce.corner_summary(rows)["covered"]["median_error"] is None


def test_align_reports_card_turned_by_90_degrees():
    corners, shift = ce.align(np.roll(CARD, 1, axis=0), CARD)
    np.testing.assert_array_equal(corners, CARD)
    assert shift % 2 == 1
    assert ce.align(np.roll(CARD, 2, axis=0), CARD)[1] == 2


def test_convergence_slope_sees_reversed_perspective():
    def trapezoid(top, bottom):
        return np.array([[-top, 0], [top, 0], [bottom, 90], [-bottom, 90]], np.float64)

    pairs = [(trapezoid(a, b), trapezoid(a, b)) for a, b in ((30, 35), (30, 40), (30, 33))]
    assert ce.convergence_slope(pairs) == pytest.approx(1)
    reversed_pairs = [(trapezoid(b, a), trapezoid(a, b)) for a, b in ((30, 35), (30, 40), (30, 33))]
    assert ce.convergence_slope(reversed_pairs) < -0.9
