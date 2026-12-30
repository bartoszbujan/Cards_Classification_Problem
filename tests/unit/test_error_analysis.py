import pandas as pd
import pytest

from cardvision.evaluation import error_analysis as ea

TRUE = ["6H", "9C", "KS", "2D"]


def _run(preds, files=("a", "b", "c", "d")):
    return pd.DataFrame({"file": files, "true": TRUE, "pred": preds,
                         "confidence": [0.9, 0.8, 0.7, 0.6]})


@pytest.fixture
def runs():
    # a: figura w obu ziarnach, b: kolor w obrębie barwy raz, c: figura i barwa raz
    return [_run(["9H", "9S", "KS", "2D"]), _run(["9H", "9C", "QH", "2D"])]


def test_error_kinds_split_rank_suit_and_color(runs):
    assert ea.error_kinds(runs) == {
        "predictions": 8, "errors": 4, "rank_only": 2, "suit_only": 1, "both": 1,
        "suit_same_color": 1, "suit_cross_color": 1}


def test_pairs_ignore_direction_and_count_distinct_images(runs):
    table = ea.confused_pairs([*runs, _run(["6H", "6C", "KS", "2D"])], "rank").set_index("pair")
    assert table.loc["6 9", ["errors", "images"]].tolist() == [3, 2]
    assert table.loc["K Q", "errors"] == 1
    assert ea.confused_pairs(runs, "suit")["pair"].tolist() == ["C S", "H S"]


def test_image_errors_lists_only_wrong_images_most_frequent_first(runs):
    table = ea.image_errors(runs)
    assert table["file"].tolist() == ["a", "b", "c"]
    assert table["wrong"].tolist() == [2, 1, 1]
    assert table["preds"].iloc[0] == "9H 9H"


def test_class_errors_have_rate_and_train_count(runs):
    table = ea.class_errors(runs, {"6H": 100}).set_index("card")
    assert table.loc["6H", ["error_rate", "train_images"]].tolist() == [1.0, 100]
    assert table.loc["2D", "errors"] == 0


def test_different_images_are_rejected(runs):
    with pytest.raises(ValueError, match="różne obrazy"):
        ea.error_kinds([runs[0], _run(TRUE, files=("a", "b", "d", "c"))])


def test_rank_correlation_uses_ranks():
    assert ea.rank_correlation([1, 2, 3], [1, 10, 1000]) == pytest.approx(1)
    assert ea.rank_correlation([1, 2, 3], [3, 2, 1]) == pytest.approx(-1)
