import itertools
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from cardvision.detection.base import Detection
from cardvision.detection.contour import ContourDetector
from cardvision.geometry.corners import CornerConfig, card_angle, find_corners, order_corners
from cardvision.geometry.pose import orient_by_shape
from cardvision.geometry.rectify import RectifyConfig, crop_card, rectify, warp_card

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


# prostowanie (F3-T7)

def _quadrant_card(w=200, h=280) -> np.ndarray:
    """Biała karta w pionie z plamą innego koloru w każdej ćwiartce - pozwala sprawdzić
    obrót i odbicie. Tło jasne jak w prawdziwej karcie, żeby wykrył ją detektor konturowy."""
    card = np.full((h, w, 3), 235, np.uint8)
    colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 0, 0)]   # czerw., ziel., nieb., czarna
    for (fx, fy), color in zip([(1, 1), (3, 1), (1, 3), (3, 3)], colors):
        cx, cy = fx * w // 4, fy * h // 4
        card[cy - h // 8: cy + h // 8, cx - w // 8: cx + w // 8] = color
    return card


def _quadrant_colors(img: np.ndarray) -> list:
    h, w = img.shape[:2]
    pts = [(w // 4, h // 4), (3 * w // 4, h // 4), (w // 4, 3 * h // 4), (3 * w // 4, 3 * h // 4)]
    return [tuple(int(v) for v in img[y, x]) for x, y in pts]


def _scene_with_card(angle=0.0, size=(800, 700)):
    """Karta z ćwiartkami wklejona w scenę pod kątem; zwraca scenę i narożniki (TL, TR, BR, BL)."""
    card = _quadrant_card()
    h, w = card.shape[:2]
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    dst = _card(cx=size[0] / 2, cy=size[1] / 2, short=w, angle=angle).astype(np.float32)
    m = cv2.getPerspectiveTransform(src, dst)
    scene = cv2.warpPerspective(card, m, size, borderValue=(40, 40, 40))
    return scene, dst


@pytest.mark.parametrize("angle", [0, 15, -40])
def test_warp_card_restores_upright_card(angle):
    scene, corners = _scene_with_card(angle)
    out, homography = warp_card(scene, corners, (160, 224))
    assert out.shape == (224, 160, 3)
    expected = _quadrant_colors(cv2.resize(_quadrant_card(), (160, 224)))
    assert _quadrant_colors(out) == expected
    # homografia przenosi narożniki na narożniki wycinka
    mapped = cv2.perspectiveTransform(corners.reshape(-1, 1, 2).astype(np.float64), homography)
    np.testing.assert_allclose(mapped.reshape(-1, 2), [[0, 0], [160, 0], [160, 224], [0, 224]], atol=1e-6)


def test_warp_card_supersamples_large_cards():
    scene, corners = _scene_with_card()
    big = cv2.resize(scene, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
    out, homography = warp_card(big, corners * 4, (160, 224))
    assert out.shape == (224, 160, 3)
    mapped = cv2.perspectiveTransform((corners * 4).reshape(-1, 1, 2).astype(np.float64), homography)
    np.testing.assert_allclose(mapped.reshape(-1, 2), [[0, 0], [160, 0], [160, 224], [0, 224]], atol=1e-6)


def test_rectify_from_contour():
    scene, corners = _scene_with_card(angle=20)
    bbox = tuple(corners.min(axis=0)) + tuple(corners.max(axis=0))
    res = rectify(scene, Detection(bbox, 0.9, contour=corners))
    assert res.rectified and res.method == "polygon"
    assert res.image.shape == (224, 160, 3)
    assert res.homography.shape == (3, 3)


def test_rectify_orders_unordered_detection_corners():
    scene, corners = _scene_with_card(angle=-10)
    bbox = tuple(corners.min(axis=0)) + tuple(corners.max(axis=0))
    shuffled = corners[[2, 0, 3, 1]]
    a = rectify(scene, Detection(bbox, 0.9, corners=shuffled))
    b = rectify(scene, Detection(bbox, 0.9, corners=corners))
    assert a.rectified
    np.testing.assert_array_equal(a.image, b.image)


def test_rectify_fallback_without_quad():
    scene, corners = _scene_with_card()
    bbox = tuple(corners.min(axis=0)) + tuple(corners.max(axis=0))
    # detekcja z samą ramką (jak z YOLO) i z konturem zdegenerowanym
    for det in (Detection(bbox, 0.9), Detection(bbox, 0.9, corners=[[0, 0], [1, 1], [2, 2], [3, 3]])):
        res = rectify(scene, det)
        assert not res.rectified and res.method == "crop"
        assert res.corners is None and res.homography is None
        assert res.image.shape == (224, 160, 3)


def test_crop_card_turns_horizontal_crop_upright_and_clips():
    image = np.zeros((300, 500, 3), np.uint8)
    out = crop_card(image, (-20, 50, 300, 200), RectifyConfig())
    assert out.shape == (224, 160, 3)
    with pytest.raises(ValueError):
        crop_card(image, (600, 400, 700, 500), RectifyConfig(crop_margin=0))


def test_rectify_config_from_repo_yaml():
    data = yaml.safe_load((REPO_ROOT / "configs" / "pipeline" / "default.yaml").read_text("utf-8"))
    cfg = RectifyConfig.from_dict(data["geometry"]["rectify"])
    assert cfg.size == (160, 224) and cfg.crop_margin == 0.05


@pytest.mark.parametrize("kwargs", [{"size": (0, 10)}, {"crop_margin": 1.0}, {"crop_margin": -0.1},
                                    {"orient_focal": 0.0}, {"card_size": (63, 0)}])
def test_rectify_config_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        RectifyConfig(**kwargs)


def _tilted_card(tilt: float, spin: float, focal=1000.0, size=(1000, 1000)) -> np.ndarray:
    """Narożniki karty 63x88 widzianej kamerą pochyloną o ``tilt`` stopni; bok 0-1 jest krótszy."""
    a, t = np.radians(spin), np.radians(tilt)
    card = np.array([[-31.5, -44], [31.5, -44], [31.5, 44], [-31.5, 44]])
    x, y = (card @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])).T
    z = 400 - y * np.sin(t)
    return np.stack([focal * x / z + size[0] / 2, focal * y * np.cos(t) / z + size[1] / 2], axis=1)


def _short_side_first(found, true) -> bool:
    shift = min(range(4), key=lambda k: np.abs(np.roll(found, k, axis=0) - true).max())
    return shift % 2 == 0


@pytest.mark.parametrize("tilt, spin", list(itertools.product((0, 25, 45, 60), (0, 20, 70, 90, 180))))
@pytest.mark.parametrize("assumed", [750.0, 1000.0, 1500.0])
def test_orientation_follows_card_shape(tilt, spin, assumed):
    true = _tilted_card(tilt, spin)
    found = orient_by_shape(order_corners(true), (1000, 1000), assumed, (63.0, 88.0))
    assert _short_side_first(found, true)
    assert not _short_side_first(order_corners(_tilted_card(60, 0)), _tilted_card(60, 0))


def test_rectify_orients_steep_card_only_when_enabled():
    true = _tilted_card(60, 0)
    detection = Detection((*true.min(axis=0), *true.max(axis=0)), 0.9, corners=true)
    image = np.zeros((1000, 1000, 3), np.uint8)
    assert not _short_side_first(rectify(image, detection, RectifyConfig(orient_focal=None)).corners, true)
    result = rectify(image, detection, RectifyConfig(orient_focal=1.0))
    assert _short_side_first(result.corners, true)
    assert np.allclose(result.corners, true)   # bok położony wyżej zostaje u góry wycinka


# odtworzenie karty zniekształconej znaną homografią (F3-T8)

CARD_W, CARD_H = 200, 280
OUT = (160, 224)
# czworokąty niżej są umowne: "perspektywa_bok" nie jest możliwym widokiem karty 63x88, więc wybór
# orientacji według kształtu słusznie by ją obrócił; tu sprawdzana jest sama homografia
PLAIN = RectifyConfig(orient_focal=None)

# czworokąty, na które rzutowana jest karta (TL, TR, BR, BL) - obrót, skos, silna perspektywa
KNOWN_QUADS = {
    "na_wprost": [[300, 210], [500, 210], [500, 490], [300, 490]],
    "obrot_30": _card(400, 350, short=200, angle=30).tolist(),
    "perspektywa_gora": [[330, 180], [470, 180], [540, 520], [260, 520]],
    "perspektywa_bok": [[280, 220], [520, 170], [520, 560], [280, 480]],
    "skos": [[250, 200], [450, 240], [520, 520], [320, 480]],
    "poziomo": _card(400, 350, short=200, angle=90).tolist(),
    "poziomo_perspektywa": [[220, 400], [230, 250], [580, 230], [570, 430]],
}


def _project(quad_name: str, size=(800, 700)):
    """Scena z kartą zniekształconą znaną homografią H (karta -> scena)."""
    card = _quadrant_card(CARD_W, CARD_H)
    src = np.array([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]], np.float32)
    dst = np.array(KNOWN_QUADS[quad_name], np.float32)
    h_known = cv2.getPerspectiveTransform(src, dst)
    scene = cv2.warpPerspective(card, h_known, size, borderValue=(40, 40, 40))
    return scene, dst, h_known


def _rot180(colors):
    return [colors[3], colors[2], colors[1], colors[0]]


def _scene_contour(scene: np.ndarray) -> np.ndarray:
    """Największy kontur maski sceny - kontur rzeczywisty (piksele), bez filtrów detektora."""
    mask = ContourDetector().binarize(scene)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return max(contours, key=cv2.contourArea).reshape(-1, 2)


def _assert_recovered(res, dst, h_known):
    """Narożniki przy znanych, homografia odwrotna do znanej, obraz zgodny z kartą."""
    assert res.rectified and res.method == "polygon"

    # tolerancja 4 px (~2% boku karty) - kontur pikselowy nie leży dokładnie na czworokącie
    err = np.linalg.norm(np.sort(res.corners, axis=0) - np.sort(dst, axis=0), axis=1)
    assert err.max() < 4.0, err

    # złożenie: karta -> scena (znana H) -> wycinek (wyznaczona) to skalowanie karty
    # do rozmiaru wycinka, z dokładnością do obrotu o 180 stopni
    composed = res.homography @ h_known
    composed /= composed[2, 2]
    card_corners = np.array([[0, 0], [CARD_W, 0], [CARD_W, CARD_H], [0, CARD_H]], np.float64)
    mapped = cv2.perspectiveTransform(card_corners.reshape(-1, 1, 2), composed).reshape(-1, 2)
    target = np.array([[0, 0], [OUT[0], 0], [OUT[0], OUT[1]], [0, OUT[1]]], np.float64)
    errs = [np.abs(mapped - t).max() for t in (target, np.roll(target, 2, axis=0))]
    assert min(errs) < 4.0, errs

    # obraz: ćwiartki na swoich miejscach (albo całość obrócona o 180 stopni, nigdy o 90
    # ani odbita), a średnia różnica pikseli niewielka
    reference = cv2.resize(_quadrant_card(CARD_W, CARD_H), OUT, interpolation=cv2.INTER_AREA)
    got = _quadrant_colors(res.image)
    expected = _quadrant_colors(reference)
    assert got in (expected, _rot180(expected)), got
    if got != expected:
        reference = cv2.rotate(reference, cv2.ROTATE_180)
    diff = np.abs(res.image.astype(int) - reference.astype(int)).mean()
    assert diff < 8, diff


@pytest.mark.parametrize("quad_name", list(KNOWN_QUADS))
def test_known_homography_is_recovered(quad_name):
    """Kontur z obrazu -> narożniki -> prostowanie odtwarza kartę sprzed zniekształcenia."""
    scene, dst, h_known = _project(quad_name)
    contour = _scene_contour(scene)
    bbox = tuple(contour.min(axis=0)) + tuple(contour.max(axis=0))
    _assert_recovered(rectify(scene, Detection(bbox, 1.0, contour=contour), PLAIN), dst, h_known)


@pytest.mark.parametrize("quad_name", list(KNOWN_QUADS))
def test_known_homography_is_recovered_through_detector(quad_name):
    """Cały przepływ z detektorem konturowym, także dla silnej perspektywy - filtry
    kształtu odnoszą się do dopasowanego czworokąta, nie do obróconego prostokąta."""
    scene, dst, h_known = _project(quad_name)
    dets = ContourDetector().detect(scene)
    assert len(dets) == 1
    _assert_recovered(rectify(scene, dets[0], PLAIN), dst, h_known)


@pytest.mark.parametrize("quad_name", ["poziomo", "poziomo_perspektywa"])
def test_horizontal_card_is_not_left_lying(quad_name):
    """Regresja z tabeli problemów Fazy 3: karta leżąca poziomo ma wyjść w pionie."""
    scene, dst, _ = _project(quad_name)
    bbox = tuple(dst.min(axis=0)) + tuple(dst.max(axis=0))
    res = rectify(scene, Detection(bbox, 0.9, contour=dst))
    expected = _quadrant_colors(cv2.resize(_quadrant_card(CARD_W, CARD_H), OUT))
    assert _quadrant_colors(res.image) in (expected, _rot180(expected))


def test_mirrored_corner_order_would_be_detected():
    """Kontrola samego testu: odbite narożniki dają obraz, który test odrzuca."""
    scene, dst, _ = _project("obrot_30")
    corners = order_corners(dst)
    mirrored = corners[[1, 0, 3, 2]]
    out, _ = warp_card(scene, mirrored, OUT)
    expected = _quadrant_colors(cv2.resize(_quadrant_card(CARD_W, CARD_H), OUT))
    assert _quadrant_colors(out) not in (expected, _rot180(expected))


@pytest.mark.parametrize(
    "contour",
    [
        [[100, 100], [200, 200], [300, 300], [400, 400]],   # współliniowe
        [[100, 100], [100, 100], [100, 100], [100, 100]],   # jeden punkt
        cv2.ellipse2Poly((300, 300), (120, 160), 0, 0, 360, 5).tolist(),   # bez narożników
    ],
)
def test_degenerate_contour_falls_back_to_crop(contour):
    scene = np.full((600, 600, 3), 40, np.uint8)
    res = rectify(scene, Detection((100, 100, 420, 470), 0.5, contour=contour))
    assert not res.rectified and res.method == "crop"
    assert res.image.shape == (OUT[1], OUT[0], 3)
