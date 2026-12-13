import pytest

from cardvision import labels

# Zapisana kolejność klas. Jeśli ten test przestanie przechodzić, zmieniła się kolejność
# w labels.py, a to unieważnia wytrenowane modele i zapisane podziały.
EXPECTED_CARDS = [
    "2C", "3C", "4C", "5C", "6C", "7C", "8C", "9C", "10C", "JC", "QC", "KC", "AC",
    "2D", "3D", "4D", "5D", "6D", "7D", "8D", "9D", "10D", "JD", "QD", "KD", "AD",
    "2H", "3H", "4H", "5H", "6H", "7H", "8H", "9H", "10H", "JH", "QH", "KH", "AH",
    "2S", "3S", "4S", "5S", "6S", "7S", "8S", "9S", "10S", "JS", "QS", "KS", "AS",
]


def test_exactly_52_unique_cards():
    assert labels.NUM_CLASSES == 52
    assert len(labels.CARDS) == 52
    assert len(set(labels.CARDS)) == 52


def test_order_is_stable():
    assert list(labels.CARDS) == EXPECTED_CARDS


@pytest.mark.parametrize("index", range(52))
def test_index_card_roundtrip(index):
    card = labels.index_to_card(index)
    assert labels.card_to_index(card) == index


@pytest.mark.parametrize("card", EXPECTED_CARDS)
def test_rank_suit_roundtrip(card):
    rank, suit = labels.card_to_rank_suit(card)
    assert rank in labels.RANKS
    assert suit in labels.SUITS
    assert labels.rank_suit_to_card(rank, suit) == card


@pytest.mark.parametrize("index", range(52))
def test_multihead_indices_roundtrip(index):
    rank_idx, suit_idx = labels.index_to_rank_suit_indices(index)
    rank, suit = labels.card_to_rank_suit(labels.index_to_card(index))
    assert labels.RANKS[rank_idx] == rank
    assert labels.SUITS[suit_idx] == suit
    assert labels.rank_suit_indices_to_index(rank_idx, suit_idx) == index


def test_every_rank_and_suit_combination_present():
    pairs = {labels.card_to_rank_suit(c) for c in labels.CARDS}
    assert pairs == {(r, s) for r in labels.RANKS for s in labels.SUITS}


@pytest.mark.parametrize("bad", ["", "1S", "11H", "AX", "as", "JOKER", "Joker", "XX"])
def test_unknown_card_raises(bad):
    with pytest.raises(ValueError):
        labels.card_to_index(bad)


@pytest.mark.parametrize("bad", [-1, 52, 100, True])
def test_index_out_of_range_raises(bad):
    with pytest.raises(ValueError):
        labels.index_to_card(bad)


def test_rank_suit_validation():
    with pytest.raises(ValueError):
        labels.rank_suit_to_card("1", "S")
    with pytest.raises(ValueError):
        labels.rank_suit_to_card("A", "X")
    with pytest.raises(ValueError):
        labels.rank_suit_indices_to_index(13, 0)
    with pytest.raises(ValueError):
        labels.rank_suit_indices_to_index(0, 4)


def test_no_joker():
    assert not any("JOKER" in c.upper() for c in labels.CARDS)
    with pytest.raises(ValueError):
        labels.parse_label("joker")


def test_suit_colors():
    assert labels.suit_color("H") == "red"
    assert labels.suit_color("D") == "red"
    assert labels.suit_color("S") == "black"
    assert labels.suit_color("C") == "black"
    reds = [c for c in labels.CARDS if labels.card_color(c) == "red"]
    assert len(reds) == 26


def test_card_display():
    assert labels.card_display("AS") == "A♠"
    assert labels.card_display("10H") == "10♥"


@pytest.mark.parametrize(
    "name, expected",
    [
        ("AS", "AS"),
        ("10h", "10H"),
        ("  qd ", "QD"),
        ("ace of spades", "AS"),
        ("Ten of Hearts", "10H"),
        ("10 of diamonds", "10D"),
        ("jack of clubs", "JC"),
        ("2 of clubs", "2C"),
    ],
)
def test_parse_label(name, expected):
    assert labels.parse_label(name) == expected


@pytest.mark.parametrize("bad", ["ace of stars", "one of spades", "spades", "back"])
def test_parse_label_rejects_unknown(bad):
    with pytest.raises(ValueError):
        labels.parse_label(bad)
