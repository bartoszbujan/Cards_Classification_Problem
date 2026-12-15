from pathlib import Path

import cv2
import numpy as np
import pytest

from cardvision.detection import postprocess as pp
from cardvision.detection.base import Detection
from cardvision.detection.contour import ContourConfig, ContourDetector, ThresholdConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


def _card_poly(cx, cy, short=100, angle=0.0, aspect=1.4) -> np.ndarray:
    box = cv2.boxPoints(((cx, cy), (short, short * aspect), angle))
    return box.astype(np.float32)


def _scene(cards, size=(800, 600), bg=40, fg=230, noise=0) -> np.ndarray:
    """Jasne karty z ciemnymi symbolami na ciemnym tle; cards = lista wielokątów (4, 2)."""
    w, h = size
    img = np.full((h, w, 3), bg, np.uint8)
    for poly in cards:
        cv2.fillPoly(img, [np.round(poly).astype(np.int32)], (fg, fg, fg))
        # symbol w środku karty - nie może dać osobnej detekcji
        c = poly.mean(axis=0).astype(int)
        cv2.circle(img, tuple(c), 12, (20, 20, 160), -1)
    if noise:
        rng = np.random.default_rng(0)
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


def _contains(det: Detection, poly: np.ndarray, tol: float = 4.0) -> bool:
    x0, y0 = poly.min(axis=0)
    x1, y1 = poly.max(axis=0)
    return np.allclose(det.bbox, (x0, y0, x1, y1), atol=tol)


def _match(dets, cards, tol=4.0) -> bool:
    return len(dets) == len(cards) and all(any(_contains(d, p, tol) for d in dets) for p in cards)


CARDS = [_card_poly(150, 150), _card_poly(450, 200, angle=25), _card_poly(300, 430, angle=-60, short=90)]


@pytest.mark.parametrize("method", ["otsu", "adaptive"])
def test_detects_separate_rotated_cards(method):
    det = ContourDetector(ContourConfig(threshold=ThresholdConfig(method=method)))
    dets = det.detect(_scene(CARDS, noise=6))
    assert _match(dets, CARDS), [d.bbox for d in dets]
    assert all(d.det_confidence > 0.9 for d in dets)
    assert all(d.contour is not None and d.corners is None for d in dets)


def test_dark_polarity_on_bright_background():
    img = 255 - _scene(CARDS)
    cfg = ContourConfig(threshold=ThresholdConfig(polarity="dark"))
    assert _match(ContourDetector(cfg).detect(img), CARDS)
    # przy złej polaryzacji jedyny kontur to tło, odrzucany przez filtr pola
    assert ContourDetector().detect(img) == []


def test_empty_scene():
    assert ContourDetector().detect(np.full((480, 640, 3), 40, np.uint8)) == []


def test_downscaled_work_image_maps_back_to_original():
    """Obraz większy niż work_size: współrzędne wracają do skali oryginału."""
    cards = [_card_poly(800, 900, short=400, angle=10), _card_poly(2200, 1200, short=350, angle=-30)]
    img = _scene(cards, size=(3000, 2000))
    dets = ContourDetector(ContourConfig(work_size=750)).detect(img)
    assert _match(dets, cards, tol=8.0), [d.bbox for d in dets]


@pytest.mark.parametrize(
    "poly,reason",
    [
        (_card_poly(300, 300, short=20), "za mała"),
        (_card_poly(300, 300, short=150, aspect=1.0), "kwadrat"),
        (_card_poly(300, 300, short=60, aspect=3.0), "za wydłużona"),
        (np.array([[200, 150], [420, 300], [200, 450]], np.float32), "trójkąt - mała prostokątność"),
    ],
)
def test_rejects_non_card_shapes(poly, reason):
    assert ContourDetector().detect(_scene([poly])) == [], reason


def test_cards_touching_short_sides_are_rejected():
    """Stykające się karty łączą się w jeden kontur; ustawione jedna nad drugą dają
    obiekt o proporcji ~2,8, odrzucany przez filtr proporcji - obie karty są gubione."""
    cards = [_card_poly(300, 200), _card_poly(300, 339)]   # boki zachodzą na siebie o 1 px
    assert ContourDetector().detect(_scene(cards)) == []


def test_cards_touching_long_sides_merge_into_one_card():
    """Znane ograniczenie detektora konturowego (F3-T5, do omówienia przy E7).

    Dwie karty 1:1,4 obok siebie tworzą prostokąt 2:1,4, czyli ~1,43 - proporcję jednej
    karty leżącej poziomo, z prostokątnością ~1. Ani filtr proporcji, ani prostokątność
    tego nie odróżnią, więc detektor zwraca jedną błędną detekcję obejmującą obie karty.
    """
    cards = [_card_poly(250, 300), _card_poly(349, 300)]
    dets = ContourDetector().detect(_scene(cards))
    assert len(dets) == 1
    merged = np.vstack(cards)
    assert _contains(dets[0], merged)


def test_cards_with_gap_are_separated():
    cards = [_card_poly(250, 300), _card_poly(380, 300)]
    assert _match(ContourDetector().detect(_scene(cards)), cards)


def test_config_from_repo_yaml():
    cfg = ContourConfig.from_yaml(REPO_ROOT / "configs" / "detector" / "contour.yaml")
    assert cfg.threshold.method == "otsu" and cfg.filters.min_aspect == 1.15
    assert _match(ContourDetector(cfg).detect(_scene(CARDS)), CARDS)


@pytest.mark.parametrize(
    "cfg",
    [
        {"threshold": {"method": "canny"}},
        {"threshold": {"polarity": "auto"}},
        {"threshold": {"block_size": 50}},
        {"blur": 4},
        {"filters": {"min_aera": 0.1}},
        {"work_sizee": 10},
    ],
)
def test_config_rejects_invalid(cfg):
    with pytest.raises((ValueError, TypeError)):
        ContourConfig.from_dict(cfg)


# postprocess


def _det(bbox, conf=0.9, contour=None):
    return Detection(bbox, conf, contour=contour)


def test_quad_shape_of_rotated_card():
    shape = pp.quad_shape(_card_poly(200, 200, short=100, angle=33))
    assert shape.fit == pytest.approx(1.0, abs=1e-3)
    assert shape.aspect == pytest.approx(1.4, abs=1e-3)
    assert shape.method == "polygon"


def test_quad_shape_accepts_perspective_trapezoid():
    """Trapez (karta w perspektywie) jest czworokątem: dopasowanie ~1, choć do obróconego
    prostokąta wypełnia tylko 75% pola - tę kartę odrzucał poprzedni filtr."""
    trapezoid = np.array([[330, 180], [470, 180], [540, 520], [260, 520]], float)
    shape = pp.quad_shape(trapezoid)
    assert shape.fit == pytest.approx(1.0, abs=1e-3)
    assert 1.15 <= shape.aspect <= 1.9


@pytest.mark.parametrize("angle", [0, 17, 45, 90, 135])
def test_quad_shape_aspect_is_rotation_invariant(angle):
    assert pp.quad_shape(_card_poly(200, 200, angle=angle)).aspect == pytest.approx(1.4, abs=1e-3)


def test_quad_shape_rejects_non_quadrilaterals():
    tri = np.array([[0, 0], [100, 0], [0, 100]], float)
    circle = cv2.ellipse2Poly((200, 200), (100, 100), 0, 0, 360, 5).astype(float)
    assert pp.quad_shape(tri) is None
    assert pp.quad_shape(circle) is None


def test_quad_shape_fit_drops_for_notched_contour():
    # karta z głębokim wcięciem: otoczka wypukła to nadal czworokąt, ale pole konturu mniejsze
    notched = np.array([[0, 0], [100, 0], [100, 140], [80, 140], [50, 20], [20, 140], [0, 140]], float)
    assert pp.quad_shape(notched).fit < 0.85


def test_filter_area_uses_contour_area():
    poly = _card_poly(200, 200, short=100, angle=45)   # ramka ~2x większa od karty
    d = _det(tuple(poly.min(0)) + tuple(poly.max(0)), contour=poly)
    image_area = 100 * 140 / 0.1
    assert pp.filter_area([d], image_area, 0.09, 0.11) == [d]


def test_iou():
    assert pp.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert pp.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert pp.iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_nms_keeps_most_confident_of_overlapping():
    a, b, c = _det((0, 0, 10, 10), 0.6), _det((1, 1, 11, 11), 0.9), _det((50, 50, 60, 60), 0.5)
    kept = pp.nms([a, b, c], 0.5)
    assert kept == [b, c]
