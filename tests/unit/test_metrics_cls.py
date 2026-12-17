"""Metryki klasyfikacji na przykładzie policzonym ręcznie.

Przykład (6 kart):

    prawda:    A♠  A♠  K♥  K♥  2♣  6♦
    predykcja: A♠  A♣  K♥  K♦  2♣  9♦

- karta poprawna w 3 z 6 -> accuracy 0,5
- figura błędna tylko w 6♦ -> 9♦ -> 5/6
- kolor błędny w A♠ -> A♣ i K♥ -> K♦ -> 4/6; obie pomyłki w obrębie barwy
- barwa zawsze poprawna -> 6/6
- per klasa: A♠ P = 1/1, R = 1/2, F1 = 2/3; K♥ tak samo; 2♣ P = R = F1 = 1;
  A♣, K♦, 9♦ przewidziane bez przykładów -> P = R = F1 = 0; 6♦ bez trafień -> 0
- klasy obecne w prawdzie lub predykcji: 7 -> macro-F1 = (2/3 + 2/3 + 1) / 7 = 1/3
"""

import numpy as np
import pytest
from sklearn.metrics import f1_score, precision_recall_fscore_support

from cardvision.evaluation import confusion as cf
from cardvision.evaluation import metrics_cls as m
from cardvision.labels import RANKS, SUITS, card_to_index

TRUE = [card_to_index(c) for c in ["AS", "AS", "KH", "KH", "2C", "6D"]]
PRED = [card_to_index(c) for c in ["AS", "AC", "KH", "KD", "2C", "9D"]]


def test_accuracy_variants():
    assert m.accuracy(TRUE, PRED) == pytest.approx(3 / 6)
    assert m.rank_accuracy(TRUE, PRED) == pytest.approx(5 / 6)
    assert m.suit_accuracy(TRUE, PRED) == pytest.approx(4 / 6)
    assert m.color_accuracy(TRUE, PRED) == pytest.approx(1.0)


def test_suit_errors_split():
    assert m.suit_errors(TRUE, PRED) == {"suit_errors": 2, "same_color": 2, "cross_color": 0}
    # A♠ -> A♥ to pomyłka poprzez barwę
    t, p = [card_to_index("AS")], [card_to_index("AH")]
    assert m.suit_errors(t, p) == {"suit_errors": 1, "same_color": 0, "cross_color": 1}
    assert m.color_accuracy(t, p) == 0.0


def test_per_class_hand_values():
    table = m.per_class(TRUE, PRED).set_index("card")
    assert len(table) == 52
    assert table.loc["AS", ["precision", "recall", "f1"]].tolist() == pytest.approx([1, 0.5, 2 / 3])
    assert table.loc["KH", ["precision", "recall", "f1"]].tolist() == pytest.approx([1, 0.5, 2 / 3])
    assert table.loc["2C", ["precision", "recall", "f1"]].tolist() == pytest.approx([1, 1, 1])
    for card in ["AC", "KD", "9D", "6D", "QS"]:
        assert table.loc[card, ["precision", "recall", "f1"]].tolist() == [0, 0, 0]
    assert table.loc["AS", "support"] == 2 and table.loc["AC", "predicted"] == 1
    assert table["support"].sum() == table["predicted"].sum() == 6


def test_macro_f1_hand_value():
    assert m.macro_f1(TRUE, PRED) == pytest.approx(1 / 3)


def test_agrees_with_sklearn():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 52, 500)
    y_pred = np.where(rng.random(500) < 0.7, y_true, rng.integers(0, 52, 500))
    assert m.macro_f1(y_true, y_pred) == pytest.approx(
        f1_score(y_true, y_pred, average="macro", zero_division=0))
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=range(52), average=None,
                                                  zero_division=0)
    table = m.per_class(y_true, y_pred)
    assert np.allclose(table["precision"], p) and np.allclose(table["recall"], r)
    assert np.allclose(table["f1"], f) and np.array_equal(table["support"], s)


def test_top_k():
    scores = np.zeros((3, 52))
    scores[0, [5, 7, 9]] = [3, 2, 1]     # prawda 9 na 3. miejscu
    scores[1, [5, 7, 9, 11]] = [4, 3, 2, 1]   # prawda 11 na 4. miejscu
    scores[2, 0] = 1                     # prawda 0 na 1. miejscu
    y = [9, 11, 0]
    assert m.top_k_accuracy(y, scores, 3) == pytest.approx(2 / 3)
    assert m.top_k_accuracy(y, scores, 1) == pytest.approx(1 / 3)
    assert m.top_k_accuracy(y, scores, 4) == 1.0
    # log-prawdopodobieństwa dają ten sam wynik co prawdopodobieństwa - liczy się kolejność
    probs = np.exp(scores) / np.exp(scores).sum(1, keepdims=True)
    assert m.top_k_accuracy(y, np.log(probs), 3) == m.top_k_accuracy(y, probs, 3)
    with pytest.raises(ValueError):
        m.top_k_accuracy(y, scores[:, :13], 3)


def test_summary():
    s = m.classification_summary(TRUE, PRED)
    assert s["n"] == 6 and s["accuracy"] == pytest.approx(0.5)
    assert s["macro_f1"] == pytest.approx(1 / 3) and "top3_accuracy" not in s
    scores = np.eye(52)[PRED]
    assert m.classification_summary(TRUE, PRED, scores)["top3_accuracy"] == pytest.approx(0.5)


def test_input_validation():
    with pytest.raises(ValueError, match="długości"):
        m.accuracy([0, 1], [0])
    with pytest.raises(ValueError, match="zakresem"):
        m.accuracy([52], [0])
    with pytest.raises(ValueError, match="Pusty"):
        m.accuracy([], [])


def test_card_confusion_hand():
    cm = cf.card_confusion(TRUE, PRED)
    assert cm.shape == (52, 52) and cm.sum() == 6
    AS, AC, KH, KD = (card_to_index(c) for c in ["AS", "AC", "KH", "KD"])
    assert cm[AS, AS] == 1 and cm[AS, AC] == 1 and cm[KH, KD] == 1
    assert cm[card_to_index("6D"), card_to_index("9D")] == 1
    assert np.trace(cm) == 3


def test_rank_and_suit_confusion_hand():
    rc = cf.rank_confusion(TRUE, PRED)
    r = RANKS.index
    assert rc.shape == (13, 13) and rc.sum() == 6 and np.trace(rc) == 5
    assert rc[r("A"), r("A")] == 2 and rc[r("K"), r("K")] == 2 and rc[r("6"), r("9")] == 1

    sc = cf.suit_confusion(TRUE, PRED)
    s = SUITS.index
    assert sc.shape == (4, 4) and np.trace(sc) == 4
    assert sc[s("S"), s("S")] == 1 and sc[s("S"), s("C")] == 1
    assert sc[s("H"), s("H")] == 1 and sc[s("H"), s("D")] == 1
    assert sc[s("C"), s("C")] == 1 and sc[s("D"), s("D")] == 1
    # przekątne macierzy częściowych zgadzają się z dokładnościami
    assert np.trace(rc) / 6 == pytest.approx(m.rank_accuracy(TRUE, PRED))
    assert np.trace(sc) / 6 == pytest.approx(m.suit_accuracy(TRUE, PRED))


def test_top_confusions_and_normalize():
    cm = np.array([[5, 3, 0], [1, 4, 3], [0, 0, 2]])
    assert cf.top_confusions(cm, ["a", "b", "c"], n=2) == [("a", "b", 3), ("b", "c", 3)]
    norm = cf.normalize_rows(np.array([[1, 3], [0, 0]]))
    assert np.allclose(norm, [[0.25, 0.75], [0, 0]])


def test_plot_confusion(tmp_path):
    for cm, labels, name in [(cf.card_confusion(TRUE, PRED), cf.CARD_LABELS, "52.png"),
                             (cf.rank_confusion(TRUE, PRED), cf.RANK_LABELS, "13.png"),
                             (cf.suit_confusion(TRUE, PRED), cf.SUIT_LABELS, "4.pdf")]:
        path = cf.plot_confusion(cm, labels, tmp_path / name, title="test", normalize=True)
        assert path.is_file() and path.stat().st_size > 1000
