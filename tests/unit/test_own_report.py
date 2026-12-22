"""Testy zestawienia wyników według sesji (F7-T10)."""

import pandas as pd
import pytest

from cardvision.evaluation.own_report import classifier_table, pipeline_table, wilson_interval


@pytest.mark.parametrize("correct, n, expected", [
    (50, 100, (0.4038, 0.5962)), (10, 10, (0.7225, 1.0)), (0, 10, (0.0, 0.2775))])
def test_wilson_interval(correct, n, expected):
    assert wilson_interval(correct, n) == pytest.approx(expected, abs=1e-4)


def test_wilson_rejects_wrong_counts():
    for correct, n in ((0, 0), (3, 2)):
        with pytest.raises(ValueError):
            wilson_interval(correct, n)


def test_classifier_results_by_session():
    table = classifier_table(pd.DataFrame({
        "file": ["S01/U01_AS.png", "S01/U01_KH.png", "S12/U01_AS.png"],
        "true": ["AS", "KH", "AS"], "pred": ["AS", "QH", "AS"]}))
    assert table.to_dict("index") == {"S01": {"n": 2, "correct": 1}, "S12": {"n": 1, "correct": 1},
                                      "razem": {"n": 3, "correct": 2}}


def test_pipeline_results_separate_covered_cards():
    cards = pd.DataFrame({
        "file": ["images/S11_N01.jpg"] * 4 + ["images/S01_U01.jpg"] * 2,
        "true": ["3C", "8H", "2S", None, "AS", "KH"],
        "pred": ["3C", "7H", None, "9D", "AS", "KH"],
        "rectified": [False, True, None, True, True, False]})
    crops = pd.DataFrame({"photo": ["S11_N01.jpg"] * 3 + ["S01_U01.jpg"] * 2,
                          "card": ["3C", "8H", "2S", "AS", "KH"], "visible": [0.4, 1, 1, 1, 1]})
    table = pipeline_table(cards, crops)
    columns = ["n", "found", "correct", "rectified", "false"]
    assert table.loc[(False, "S11"), columns].tolist() == [2, 1, 0, 1, 1]
    assert table.loc[(False, "S01"), columns].tolist() == [2, 2, 2, 1, 0]
    assert table.loc[(False, "razem"), columns].tolist() == [4, 3, 2, 2, 1]
    assert table.loc[(True, "razem"), columns].tolist() == [1, 1, 1, 0, 0]
    with pytest.raises(ValueError):
        pipeline_table(cards, crops.iloc[1:])
