"""Testy podziału własnego zbioru na poziomie sesji (F7-T9)."""

from __future__ import annotations

import csv
import importlib.util
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import pytest

from cardvision.labels import CARDS

REPO_ROOT = Path(__file__).resolve().parents[2]
METADATA = REPO_ROOT / "data" / "metadata"
SPLITS = REPO_ROOT / "data" / "splits"
_spec = importlib.util.spec_from_file_location(
    "build_own_split", REPO_ROOT / "scripts" / "build_own_split.py")
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


def rows(name: str) -> list[dict]:
    with (METADATA / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def crops() -> dict:
    return json.loads((SPLITS / "own_crops_v3.json").read_text(encoding="utf-8"))["splits"]


@pytest.fixture(scope="module")
def scenes() -> dict:
    return json.loads((SPLITS / "own_scenes_v3.json").read_text(encoding="utf-8"))["splits"]


def test_sessions_photos_and_layouts_are_disjoint(crops, scenes):
    photos = {f"images/{p['file']}": p for p in rows("photos.csv")}
    planned = {s["session_id"]: s["split"] for s in rows("sessions.csv")}
    layouts = {}
    for name, entries in scenes.items():
        assert {planned[e["session"]] for e in entries} == {name}
        assert all(photos[e["file"]]["session_id"] == e["session"] for e in entries)
        layouts[name] = {photos[e["file"]]["layout_id"] for e in entries}
    for a, b in combinations(layouts, 2):
        assert not layouts[a] & layouts[b], (a, b)
    for name, entries in crops.items():
        assert {planned[e["session"]] for e in entries} <= {name.removesuffix("_covered")}
        assert all(e["file"].startswith(e["session"] + "/") for e in entries)


def test_every_photo_and_card_is_used_once(crops, scenes):
    listed = {r["file"]: r for r in rows("crops.csv")}
    used = Counter(e["file"] for entries in crops.values() for e in entries)
    assert used == Counter(listed.keys())
    for name, entries in crops.items():
        assert all(listed[e["file"]]["card"] == e["label"] for e in entries)
        assert {float(listed[e["file"]]["visible"]) < 1 for e in entries} <= {
            name.endswith("_covered")}
    assert Counter(e["file"] for entries in scenes.values() for e in entries) == Counter(
        f"images/{p['file']}" for p in rows("photos.csv"))
    assert Counter(c for entries in scenes.values() for e in entries for c in e["classes"]) == (
        Counter(r["card"] for r in listed.values()))


def test_all_classes_are_in_every_part(crops):
    for name in ("test", "tune", "tune_angle", "test_angle"):
        assert {e["label"] for e in crops[name]} == set(CARDS)


def test_new_versions_keep_old_parts_unchanged():
    for name in ("own_crops", "own_scenes"):
        v1, v2, v3 = (json.loads((SPLITS / f"{name}_{v}.json").read_text(encoding="utf-8"))["splits"]
                      for v in ("v1", "v2", "v3"))
        assert v1 == {part: v2[part] for part in v1}
        assert v2 == {part: v3[part] for part in v2}


def test_build_reproduces_repository_files(tmp_path):
    script.build(output=tmp_path)
    for name in ("own_crops_v1.json", "own_scenes_v1.json", "own_crops_v2.json", "own_scenes_v2.json",
                 "own_crops_v3.json", "own_scenes_v3.json"):
        assert (tmp_path / name).read_text(encoding="utf-8") == (
            SPLITS / name).read_text(encoding="utf-8")


def write_metadata(root: Path, tune_layout: str = "DU01", split: str = "tune") -> None:
    tables = {
        "sessions.csv": ["session_id,split", "S01,test", f"S13,{split}"],
        "photos.csv": ["file,session_id,layout_id", "S01_U01.jpg,S01,U01",
                       f"S13_X.jpg,S13,{tune_layout}"],
        "crops.csv": ["file,photo,session_id,card,visible", "S01/U01_AS.png,S01_U01.jpg,S01,AS,0.5",
                      "S13/X_KH.png,S13_X.jpg,S13,KH,1.000"]}
    for name, lines in tables.items():
        (root / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_covered_cards_are_kept_apart(tmp_path):
    write_metadata(tmp_path)
    crops, _ = script.own_splits(tmp_path)
    assert {name: [e["label"] for e in entries] for name, entries in crops.items()} == {
        "test": [], "test_covered": ["AS"], "tune": ["KH"], "tune_covered": []}


def test_planned_session_without_photos_is_skipped(tmp_path):
    write_metadata(tmp_path)
    with (tmp_path / "sessions.csv").open("a", encoding="utf-8") as f:
        f.write("S15,tune_angle\n")
    _, scenes = script.own_splits(tmp_path)
    assert set(scenes) == {"test", "tune"}


@pytest.mark.parametrize("change, message", [
    ({"tune_layout": "U01"}, "Te same układy"), ({"split": "train"}, "Nieznany podział")])
def test_wrong_metadata_is_rejected(tmp_path, change, message):
    write_metadata(tmp_path, **change)
    with pytest.raises(ValueError, match=message):
        script.own_splits(tmp_path)
