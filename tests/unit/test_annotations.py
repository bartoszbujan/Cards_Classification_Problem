"""Testy anotacji własnych zdjęć (F7-T7)."""

from __future__ import annotations

import importlib.util
import json
import os
import random
from pathlib import Path

import cv2
import numpy as np
import pytest

from cardvision.datasets.annotations import (
    CardAnnotation, bounding_box, card_pose, find_problems, focal_pixels, guide_lines, make_annotation,
    mark_hidden_corners, read_annotations, visible_fractions, write_annotations)
from cardvision.datasets.own_index import OwnPhoto, load_own_photos
from cardvision.evaluation.pipeline_eval import load_annotated

REPO_ROOT = Path(__file__).resolve().parents[2]
SIZE = (4284, 5712)
FOCAL = focal_pixels(26, *SIZE)
CARD = (63.0, 88.0)


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def project(tilt: float, spin: float, offset=(0.0, 0.0), distance: float = 400) -> np.ndarray:
    """Narożniki karty obróconej na stole o ``spin``, przy telefonie pochylonym o ``tilt``."""
    w, h = CARD
    model = np.array([[-w, -h, 0], [w, -h, 0], [w, h, 0], [-w, h, 0]]) / 2
    s, t = np.radians([spin, tilt])
    in_plane = np.array([[np.cos(s), -np.sin(s), 0], [np.sin(s), np.cos(s), 0], [0, 0, 1]])
    tilting = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    pts = (model @ in_plane.T + [*offset, 0]) @ tilting.T + [0, 0, distance]
    return pts[:, :2] / pts[:, 2:] * FOCAL + np.array(SIZE) / 2


def square(x: float, y: float, side: float = 10, card: str = "AS", approx=()) -> CardAnnotation:
    return CardAnnotation(card, ((x, y), (x + side, y), (x + side, y + side), (x, y + side)), approx)


@pytest.mark.parametrize("tilt", [0, 25, 50, 60])
@pytest.mark.parametrize("spin", [0, 40, 90, 200])
def test_clicks_in_any_order_give_card_corners(tilt, spin):
    true = project(tilt, spin, offset=(40, -30))
    order = random.Random(tilt + spin).sample(range(4), 4)
    a = make_annotation("AS", [tuple(true[i]) for i in order], [i == 2 for i in order],
                        SIZE, FOCAL, CARD)
    # indeksy narożne są symetryczne, więc obrót o 180 stopni jest równoważny
    shift = min((0, 2), key=lambda k: np.abs(a.points - np.roll(true, k, axis=0)).max())
    assert np.allclose(a.points, np.roll(true, shift, axis=0), atol=0.1)
    assert a.approx == ((2 + shift) % 4 + 1,)


def test_pose_angles():
    pose = card_pose(project(35, 20), SIZE, FOCAL, CARD)
    assert pose.camera_tilt == pytest.approx(35, abs=0.2)
    assert pose.view_angle == pytest.approx(35, abs=0.2)
    assert pose.error < 1e-3
    # karta z boku kadru widziana jest pod kątem mimo ujęcia prosto z góry
    side = card_pose(project(0, 0, offset=(200, 0)), SIZE, FOCAL, CARD)
    assert side.camera_tilt < 1
    assert side.view_angle == pytest.approx(np.degrees(np.arctan(200 / 400)), abs=0.5)


@pytest.mark.parametrize("hidden", range(4))
def test_guides_cross_at_the_hidden_corner(hidden):
    card = project(0, 25)
    lines = guide_lines(np.delete(card, hidden, axis=0))
    away = [abs(np.cross(np.append(d, 0), np.append(card[hidden] - p, 0))[2]) for p, d in lines]
    assert sorted(away)[1] < 1e-6 and sorted(away)[2] > 100


def test_guides_for_an_edge():
    lines = guide_lines([(0, 0), (10, 0)])
    assert [abs(d).tolist() for _, d in lines] == [[1, 0], [0, 1], [0, 1]]
    assert guide_lines([]) == guide_lines([(1, 1)]) == guide_lines(np.zeros((4, 2))) == []


def test_non_convex_clicks_are_rejected():
    with pytest.raises(ValueError):
        make_annotation("AS", [(0, 0), (100, 0), (50, 20), (50, 100)], [False] * 4,
                        SIZE, FOCAL, CARD)


def test_rotation_moves_approx_marks():
    a = CardAnnotation("AS", ((0, 0), (1, 0), (1, 2), (0, 2)), (1, 3))
    b = a.rotated()
    marked = {b.corners[i - 1] for i in b.approx}
    assert marked == {(0, 0), (1, 2)} and b.corners[0] == (1, 0)
    assert a.rotated().rotated().rotated().rotated() == a


def test_box_covers_whole_card_and_is_clipped():
    assert bounding_box(square(-5, 95, 20), 100, 100).tolist() == [0, 95, 15, 100]


def test_visible_fraction_uses_stacking_order():
    bottom, top = square(0, 0, 100), square(50, 0, 100, "KH")
    assert visible_fractions([bottom, top]) == pytest.approx([0.5, 1.0], abs=0.01)
    assert visible_fractions([top, bottom]) == pytest.approx([0.5, 1.0], abs=0.01)
    assert visible_fractions([]) == []


def test_hidden_corners_follow_stacking_order():
    bottom, top = square(0, 0, 100, approx=(1,)), square(50, 50, 100, "KH")
    assert [c.approx for c in mark_hidden_corners([bottom, top])] == [(3,), ()]
    assert [c.approx for c in mark_hidden_corners([top, bottom])] == [(1,), ()]
    assert mark_hidden_corners([bottom])[0].approx == ()


def test_csv_round_trip_keeps_order(tmp_path):
    data = {"b.jpg": [square(5, 5), square(1, 1, card="2C", approx=(2, 4))], "a.jpg": [square(0, 0)]}
    write_annotations(data, tmp_path / "x.csv")
    assert read_annotations(tmp_path / "x.csv") == data
    assert [p.name for p in tmp_path.iterdir()] == ["x.csv"]
    assert read_annotations(tmp_path / "brak.csv") == {}


def test_find_problems():
    good = CardAnnotation("AS", tuple(map(tuple, project(10, 5))))
    wide = CardAnnotation("KH", ((0, 0), (900, 0), (900, 300), (0, 300)))
    hidden = CardAnnotation("2C", ((-9, 0), (900, 0), (900, 300), (0, 300)), (1,))
    expected = {"a.jpg": ["AS", "KH", "2C"]}

    def check(cards):
        poses = {"a.jpg": [card_pose(a.points, SIZE, FOCAL, CARD) for a in cards]}
        return find_problems({"a.jpg": cards}, expected, {"a.jpg": SIZE}, poses)

    assert len(check([good, wide, hidden])) == 1 and "KH" in check([good, wide, hidden])[0]
    text = "\n".join(check([good, good]))
    assert "brak kart KH 2C" in text and "powtórzone AS" in text


@pytest.mark.parametrize("x, count", [(-3, 0), (-30, 1)])
def test_corner_slightly_outside_the_frame_is_allowed(x, count):
    card = CardAnnotation("AS", ((x, 10), (x + 252, 10), (x + 252, 362), (x, 362)))
    poses = {"a.jpg": [card_pose(card.points, SIZE, FOCAL, CARD)]}
    problems = find_problems({"a.jpg": [card]}, {"a.jpg": ["AS"]}, {"a.jpg": SIZE}, poses)
    assert sum("poza kadrem" in p for p in problems) == count


def test_own_photos_cover_the_plan():
    photos = load_own_photos(REPO_ROOT / "data" / "metadata")
    assert len(photos) == 104 and sum(len(p.cards) for p in photos) == 748
    assert {p.card_size for p in photos if p.session_id == "S12"} == {(57.0, 89.0)}


@pytest.fixture
def photo() -> OwnPhoto:
    return OwnPhoto("S01_U01.jpg", "S01", "U01", "straight", ("AS", "KH"), SIZE, FOCAL, CARD)


def test_export_is_readable_by_evaluation(tmp_path, photo):
    first = CardAnnotation("AS", tuple(map(tuple, project(10, 5))))
    second = CardAnnotation("KH", tuple(map(tuple, project(10, 5, offset=(100, 0)))))
    load_script("export_annotations").export_yolo([photo], {photo.file: [first, second]}, tmp_path)
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"root": str(tmp_path), "splits": {
        "test": [{"file": f"images/{photo.file}"}]}}), encoding="utf-8")
    loaded = load_annotated(split, "test")[0]
    assert loaded.cards == ("AS", "KH")
    assert np.allclose(loaded.boxes_xyxy(*SIZE)[0], bounding_box(first, *SIZE), atol=0.01)


def test_window_saves_and_undoes_cards(tmp_path, photo):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    image = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    cv2.imwrite(str(tmp_path / "a.jpg"), image)
    (tmp_path / "a.jpg").rename(tmp_path / photo.file)
    output = tmp_path / "out.csv"
    window = load_script("annotate_photos").AnnotationWindow([photo], tmp_path, output)
    window.photo_list.setCurrentRow(0)
    window.show_loupe(QPointF(5, 5))

    for i, (x, y) in enumerate(project(10, 5)):
        window.add_click(QPointF(x, y), i == 0)
    saved = read_annotations(output)[photo.file]
    assert [a.card for a in saved] == ["AS"] and len(saved[0].approx) == 1
    assert window.card == "KH"

    window.select_card("AS")
    x, y = saved[0].corners[0]
    window.grab(QPointF(x + 2, y), 5)
    window.drag(QPointF(x + 20, y))
    window.drop()
    assert read_annotations(output)[photo.file][0].corners[0] == (round(x + 20, 1), y)

    window.undo()
    assert read_annotations(output) == {} and window.card == "AS"

    window.toggle_guides()
    for x, y in project(10, 5)[:3]:
        window.add_click(QPointF(x, y), False)
    window.hover(QPointF(*project(10, 5)[3]))
    assert len(window.click_lines()) == 4 and len(window.cursor_lines) == 2
    window.add_click(QPointF(*project(10, 5)[3]), True)
    assert window.click_lines() == [] == window.cursor_lines
    window.close()
    app.processEvents()
