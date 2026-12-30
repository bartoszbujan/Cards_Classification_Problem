import pandas as pd
import pytest

from cardvision.evaluation.rectification import accuracy_table, angle_bin, decide, with_total


def _cards(correct: dict[tuple[str, int], list[int]]) -> pd.DataFrame:
    return pd.DataFrame([{"variant": v, "seed": s, "correct": bool(c), "group": "g"}
                         for (v, s), values in correct.items() for c in values])


def test_angle_bins():
    assert angle_bin(pd.Series([0, 14.9, 15, 30, 44.9, 45, 72])).tolist() == [
        "0–15°", "0–15°", "15–30°", "30–45°", "30–45°", ">45°", ">45°"]


def test_accuracy_table():
    cards = _cards({("P", 1): [1, 1, 1, 1], ("P", 2): [1, 1, 0, 0], ("B", 1): [0, 0, 0, 1]})
    table = accuracy_table(with_total(cards, "group"), ["group"]).set_index(["group", "variant"])
    p = table.loc[("razem", "P")]
    assert (p["n"], p["mean"], p["min"], p["max"]) == (4, 0.75, 0.5, 1.0)
    assert p["ci_low"] < 0.75 < p["ci_high"]
    assert table.loc[("g", "B"), "mean"] == 0.25


def test_accuracy_table_needs_the_same_cards():
    with pytest.raises(ValueError):
        accuracy_table(_cards({("P", 1): [1, 1], ("P", 2): [1]}), ["group"])


@pytest.mark.parametrize("p, b, result", [
    ([1, 1], [1, 0], "korekcja"), ([1, 0], [1, 0], "bez wyraźnej różnicy"),
    ([0, 0], [1, 0], "bez korekcji")])
def test_decision_rule(p, b, result):
    d = decide(_cards({("P", 1): p, ("P", 2): p, ("B", 1): b, ("B", 2): b}))
    assert d["result"] == result and d["cards"] == 2
