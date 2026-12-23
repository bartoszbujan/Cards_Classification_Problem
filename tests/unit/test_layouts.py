"""Testy układów kart i planu sesji zdjęciowych (F7-T1)."""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import pytest
import yaml

from cardvision.datasets.layouts import build_layouts
from cardvision.labels import CARDS

REPO_ROOT = Path(__file__).resolve().parents[2]
METADATA = REPO_ROOT / "data" / "metadata"
CONFIG = yaml.safe_load(
    (REPO_ROOT / "configs" / "data" / "layouts.yaml").read_text(encoding="utf-8"))


def read_csv(name: str) -> list[dict[str, str]]:
    with (METADATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def expand(layout_range: str) -> list[str]:
    match = re.fullmatch(r"([A-Z]+)(\d+)-\1(\d+)", layout_range)
    assert match, layout_range
    prefix, first, last = match.groups()
    return [f"{prefix}{i:02d}" for i in range(int(first), int(last) + 1)]


def test_card_does_not_repeat_within_layout():
    layouts = build_layouts({"X": [{"arrangement": "straight", "sizes": [10] * 30}]}, seed=1)
    assert all(len(set(x.cards)) == 10 for x in layouts)


def test_full_deck_covers_all_classes():
    layouts = build_layouts({"X": [{"arrangement": "straight", "sizes": [9, 9, 9, 9, 8, 8]}]},
                            seed=1)
    assert sorted(c for x in layouts for c in x.cards) == sorted(CARDS)


def test_changing_one_group_keeps_the_others():
    a = [{"arrangement": "straight", "sizes": [5, 5]}]
    b = [{"arrangement": "fan", "sizes": [3]}]
    alone = build_layouts({"B": b}, seed=1)
    assert build_layouts({"A": a, "B": b}, seed=1)[-1:] == alone


@pytest.mark.parametrize("part", [
    {"arrangement": "pile", "sizes": [3]},
    {"arrangement": "straight", "sizes": [0]},
    {"arrangement": "straight", "sizes": [53]},
])
def test_invalid_specification(part):
    with pytest.raises(ValueError):
        build_layouts({"X": [part]}, seed=1)


def test_saved_layouts_match_config():
    expected = [(x.layout_id, x.arrangement, str(i), c)
                for x in build_layouts(CONFIG["groups"], CONFIG["seed"])
                for i, c in enumerate(x.cards, start=1)]
    saved = [tuple(row.values()) for row in read_csv("layouts.csv")]
    assert saved == expected


def test_sessions_agree_with_layouts():
    cards = defaultdict(list)
    for row in read_csv("layouts.csv"):
        cards[row["layout_id"]].append(row["card"])
    for session in read_csv("sessions.csv"):
        ids = expand(session["layouts"])
        assert int(session["n_photos"]) == len(ids), session["session_id"]
        assert int(session["n_cards"]) == sum(len(cards[i]) for i in ids), session["session_id"]


def test_tuning_layouts_are_not_used_in_test_sessions():
    used = defaultdict(set)
    for session in read_csv("sessions.csv"):
        used[session["split"]].update(expand(session["layouts"]))
    assert used["test"] and used["tune"]
    for a, b in combinations(used, 2):
        assert not used[a] & used[b], (a, b)


def test_session_metadata_is_complete():
    for session in read_csv("sessions.csv"):
        # sesja zaplanowana nie ma jeszcze daty (F7-T13)
        empty = [k for k, v in session.items() if not v and k not in ("notes", "date")]
        assert not empty, (session["session_id"], empty)


def test_photo_list_agrees_with_sessions():
    photos = [(p["session_id"], p["layout_id"]) for p in read_csv("photos.csv")]
    assert photos == [(s["session_id"], layout) for s in read_csv("sessions.csv") if s["date"]
                      for layout in expand(s["layouts"])]
