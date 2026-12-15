import itertools
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from cardvision.geometry.corners import CornerConfig, card_angle, find_corners, order_corners

REPO_ROOT = Path(__file__).resolve().parents[2]


def _card(cx=300, cy=300, short=100, angle=0.0, aspect=1.4) -> np.ndarray:
    """Narożniki karty w kolejności TL, TR, BR, BL dla karty pionowej obróconej o ``angle``."""
    w, h = short, short * aspect
    base = np.array([[-w / 2, -h / 2], [w / 2, -h / 2], [w / 2, h / 2], [-w / 2, h / 2]])
    a = np.radians(angle)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return base @ rot.T + (cx, cy)


def _sides(c):
    return np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1)


def _assert_valid_order(c):
    """Kolejność zgodna ze wskazówkami zegara, pierwszy bok krótszy (karta w pionie)."""
    signed = 0.5 * sum(c[i, 0] * c[(i + 1) % 4, 1] - c[(i + 1) % 4, 0] * c[i, 1] for i in range(4))
    assert signed > 0   # oś y w dół: dodatnie pole = zgodnie ze wskazówkami zegara
    s = _sides(c)
    assert s[0] + s[2] <= s[1] + s[3]


@pytest.mark.parametrize("perm", list(itertools.permutations(range(4))))
def test_order_is_independent_of_input_order(perm):
    card = _card(angle=12)
    np.testing.assert_allclose(order_corners(card[list(perm)]), card)


@pytest.mark.parametrize("angle", [-30, -10, 0, 10, 30, 44, 46])
def test_upright_card_keeps_its_corners(angle):
    """Karta odchylona od pionu o mniej niż 90 stopni: TL pozostaje u góry po lewej."""
    card = _card(angle=angle)
    rng = np.random.default_rng(angle + 100)
    np.testing.assert_allclose(order_corners(card[rng.permutation(4)]), card)


@pytest.mark.parametrize("angle", [90, -90, 80, 135, 180, 270, 1, 359])
def test_any_rotation_gives_upright_order(angle):
    out = order_corners(_card(angle=angle))
    _assert_valid_order(out)
    # pierwszy bok jest górną krawędzią: jego środek leży wyżej niż środek dolnej
    assert (out[0, 1] + out[1, 1]) <= (out[2, 1] + out[3, 1]) + 1e-9


def test_horizontal_card_is_turned_upright():
    card = _card(angle=90)   # karta leżąca poziomo
    out = order_corners(card)
    _assert_valid_order(out)
    assert abs(abs(card_angle(out)) - 90) < 1e-6


def test_perspective_distorted_card():
    # górna krawędź skrócona perspektywą; dłuższe boki nadal pionowe
    quad = np.array([[220, 100], [330, 100], [360, 300], [190, 300]], float)
    for perm in itertools.permutations(range(4)):
        np.testing.assert_allclose(order_corners(quad[list(perm)]), quad)


@pytest.mark.parametrize(
    "pts",
    [
        [[0, 0], [1, 1], [2, 2], [3, 3]],     # współliniowe
        [[0, 0], [0, 0], [5, 0], [0, 7]],     # powtórzony punkt
        [[0, 0], [1, 0], [2, 0]],             # za mało punktów
    ],
)
def test_degenerate_points_raise(pts):
    with pytest.raises(ValueError):
        order_corners(pts)


@pytest.mark.parametrize("angle", [0, 20, 45, 90, 160])
def test_card_angle(angle):
    expected = ((angle + 90) % 180) - 90   # dłuższa oś karty: kąt modulo 180
    out = order_corners(_card(angle=angle))
    got = card_angle(out)
    assert min(abs(got - expected), abs(abs(got - expected) - 180)) < 1e-6


def _rounded_card_contour(angle=20, short=200, radius=14):
    """Kontur karty z zaokrąglonymi rogami, jak z findContours."""
    img = np.zeros((600, 600), np.uint8)
    w, h = short, int(short * 1.4)
    card = np.zeros((h + 2, w + 2), np.uint8)
    cv2.rectangle(card, (1 + radius, 1), (w - radius, h), 255, -1)
    cv2.rectangle(card, (1, 1 + radius), (w, h - radius), 255, -1)
    for cx, cy in [(1 + radius, 1 + radius), (w - radius, 1 + radius), (1 + radius, h - radius), (w - radius, h - radius)]:
        cv2.circle(card, (cx, cy), radius, 255, -1)
    m = cv2.getRotationMatrix2D(((w + 2) / 2, (h + 2) / 2), angle, 1.0)
    m[:, 2] += (300 - (w + 2) / 2, 300 - (h + 2) / 2)
    img = cv2.warpAffine(card, m, (600, 600))
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return max(contours, key=cv2.contourArea)


@pytest.mark.parametrize("angle", [0, 20, -35, 90])
def test_find_corners_on_rounded_card(angle):
    quad = find_corners(_rounded_card_contour(angle=angle))
    assert quad is not None and quad.method == "polygon"
    _assert_valid_order(quad.corners)
    s = _sides(quad.corners)
    assert (s[1] + s[3]) / (s[0] + s[2]) == pytest.approx(1.4, abs=0.08)


def test_find_corners_fallback_to_min_area_rect():
    # prostokąt ze ściętym jednym rogiem: 5 wierzchołków przy małej tolerancji
    pentagon = np.array([[0, 0], [100, 0], [100, 110], [70, 140], [0, 140]], float)
    quad = find_corners(pentagon, CornerConfig(approx_eps=0.005))
    assert quad is not None and quad.method == "min_area_rect"
    _assert_valid_order(quad.corners)


def test_find_corners_rejects_round_and_degenerate():
    circle = cv2.ellipse2Poly((200, 200), (100, 100), 0, 0, 360, 5)
    assert find_corners(circle) is None
    assert find_corners([[0, 0], [10, 10], [20, 20], [30, 30]]) is None
    assert find_corners([[0, 0], [10, 0], [0, 10]]) is None


def test_corner_config_from_repo_yaml():
    data = yaml.safe_load((REPO_ROOT / "configs" / "pipeline" / "default.yaml").read_text("utf-8"))
    cfg = CornerConfig(**data["geometry"]["corners"])
    assert cfg.approx_eps == 0.02 and cfg.fallback_max_vertices == 6


@pytest.mark.parametrize("kwargs", [{"approx_eps": 0}, {"approx_eps": 1.5}, {"fallback_max_vertices": 3}])
def test_corner_config_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        CornerConfig(**kwargs)
