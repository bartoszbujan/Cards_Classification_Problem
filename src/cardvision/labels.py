"""Etykiety 52 kart - jedyne miejsce w projekcie, które definiuje klasy i ich kolejność.

Kod karty to figura + kolor, np. ``"AS"`` (as pik), ``"10H"`` (dziesiątka kier).
Kolejność figur: 2-10, J, Q, K, A. Kolejność kolorów: trefl, karo, kier, pik
(alfabetycznie po angielsku: clubs, diamonds, hearts, spades).

Indeks klasy = indeks koloru * 13 + indeks figury, więc 0 to ``"2C"``, a 51 to ``"AS"``.
Tej kolejności nie wolno zmieniać - od niej zależą wytrenowane modele i zapisane
podziały danych. Moduł celowo nie importuje niczego z reszty projektu.
"""

from __future__ import annotations

import re

RANKS: tuple[str, ...] = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")
SUITS: tuple[str, ...] = ("C", "D", "H", "S")

NUM_RANKS = len(RANKS)
NUM_SUITS = len(SUITS)
NUM_CLASSES = NUM_RANKS * NUM_SUITS

CARDS: tuple[str, ...] = tuple(rank + suit for suit in SUITS for rank in RANKS)

SUIT_SYMBOLS = {"C": "♣", "D": "♦", "H": "♥", "S": "♠"}
RED_SUITS = frozenset({"D", "H"})

_CARD_TO_INDEX = {card: i for i, card in enumerate(CARDS)}
_RANK_TO_INDEX = {rank: i for i, rank in enumerate(RANKS)}
_SUIT_TO_INDEX = {suit: i for i, suit in enumerate(SUITS)}


def card_to_index(card: str) -> int:
    """Zwraca indeks klasy (0-51) dla kodu karty."""
    try:
        return _CARD_TO_INDEX[card]
    except KeyError:
        raise ValueError(f"Nieznana karta: {card!r}") from None


def index_to_card(index: int) -> str:
    """Zwraca kod karty dla indeksu klasy."""
    # bool jest podklasą int, a ujemne indeksy po cichu działałyby na krotce
    if isinstance(index, bool) or not 0 <= index < NUM_CLASSES:
        raise ValueError(f"Indeks klasy poza zakresem 0-{NUM_CLASSES - 1}: {index!r}")
    return CARDS[index]


def card_to_rank_suit(card: str) -> tuple[str, str]:
    """Rozkłada kod karty na (figura, kolor)."""
    card_to_index(card)  # walidacja
    return card[:-1], card[-1]


def rank_suit_to_card(rank: str, suit: str) -> str:
    """Składa kod karty z figury i koloru."""
    if rank not in _RANK_TO_INDEX:
        raise ValueError(f"Nieznana figura: {rank!r}")
    if suit not in _SUIT_TO_INDEX:
        raise ValueError(f"Nieznany kolor: {suit!r}")
    return rank + suit


def index_to_rank_suit_indices(index: int) -> tuple[int, int]:
    """Indeks klasy -> (indeks figury, indeks koloru); cele dla modelu z dwiema głowami."""
    index_to_card(index)  # walidacja
    return index % NUM_RANKS, index // NUM_RANKS


def rank_suit_indices_to_index(rank_index: int, suit_index: int) -> int:
    """(indeks figury, indeks koloru) -> indeks klasy 52-klasowej."""
    if not 0 <= rank_index < NUM_RANKS:
        raise ValueError(f"Indeks figury poza zakresem: {rank_index!r}")
    if not 0 <= suit_index < NUM_SUITS:
        raise ValueError(f"Indeks koloru poza zakresem: {suit_index!r}")
    return suit_index * NUM_RANKS + rank_index


def suit_color(suit: str) -> str:
    """Barwa koloru: ``"red"`` albo ``"black"`` (do metryk z sekcji 10.2 planu)."""
    if suit not in _SUIT_TO_INDEX:
        raise ValueError(f"Nieznany kolor: {suit!r}")
    return "red" if suit in RED_SUITS else "black"


def card_color(card: str) -> str:
    """Barwa karty: ``"red"`` albo ``"black"``."""
    return suit_color(card_to_rank_suit(card)[1])


def card_display(card: str) -> str:
    """Nazwa do wyświetlenia w GUI i na wykresach, np. ``"A♠"``."""
    rank, suit = card_to_rank_suit(card)
    return rank + SUIT_SYMBOLS[suit]


# Słowne nazwy używane w publicznych zbiorach danych. Na razie obsługiwany jest zapis
# "<figura> of <kolor>"; po wybraniu zbiorów w F2 słownik zostanie dopasowany do nich.
_RANK_WORDS = {
    "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "jack": "J", "queen": "Q", "king": "K",
    "ace": "A",
}
_SUIT_WORDS = {"clubs": "C", "diamonds": "D", "hearts": "H", "spades": "S"}


def parse_label(name: str) -> str:
    """Zamienia etykietę z zewnętrznego zbioru na kod kanoniczny.

    Przyjmuje kod kanoniczny (``"AS"``, ``"10h"``) albo zapis słowny
    (``"ace of spades"``). Joker i inne nieznane etykiety dają ``ValueError``.
    """
    text = name.strip()
    upper = text.upper()
    if upper in _CARD_TO_INDEX:
        return upper

    match = re.fullmatch(r"(\w+)\s+of\s+(\w+)", text.lower())
    if match:
        rank_word, suit_word = match.groups()
        rank = _RANK_WORDS.get(rank_word, rank_word.upper())
        suit = _SUIT_WORDS.get(suit_word)
        if suit is not None and rank in _RANK_TO_INDEX:
            return rank + suit

    raise ValueError(f"Nie da się zamienić etykiety na kartę: {name!r}")
