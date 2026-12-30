import cv2
import numpy as np
import pytest

from cardvision.classification.augment import build_augmentation
from cardvision.classification.box_crop import CARD_ASPECT, BoxCrop, view_homography
from cardvision.geometry.pose import card_pose
from cardvision.synth.compose import project

SIZE = (160, 224)
CORNERS = np.array([[0, 0], [160, 0], [160, 224], [0, 224]], float)
# bez zdjęć teł, żeby test nie zależał od lokalnych plików
PROCEDURAL = {"procedural_prob": 1.0, "pattern_prob": 0.0}


def _card():
    return np.full((224, 160, 3), (250, 10, 10), np.uint8)


def _apply(image, seed=0, **params):
    policy = build_augmentation({"transforms": [{"type": "BoxCrop", **PROCEDURAL, **params}]}, seed)
    return policy(image)


def test_front_view_keeps_card_shape():
    pts = project(view_homography(SIZE, 0, 0, 0, 5), CORNERS)[0]
    width, height = pts[2] - pts[0]
    assert height / width == pytest.approx(CARD_ASPECT)
    assert height == pytest.approx(1 / 5)
    np.testing.assert_allclose(pts.mean(axis=0), 0, atol=1e-12)


@pytest.mark.parametrize("tilt", [0, 20, 45, 70])
@pytest.mark.parametrize("direction", [0, 130])
def test_tilt_is_the_view_angle(tilt, direction):
    # ten sam pomiar kąta, którym opisane są własne zdjęcia
    pts = project(view_homography(SIZE, 35, tilt, direction, 4), CORNERS)[0] * 1000 + 500
    pose = card_pose(pts, (1000, 1000), 1000, (63, 88))
    assert pose.view_angle == pytest.approx(tilt, abs=0.5)
    assert pose.error < 1e-3


def test_output_shape_and_reproducibility():
    image = np.random.default_rng(0).integers(0, 256, (224, 160, 3), np.uint8)
    out = _apply(image, seed=3)
    assert out.shape == image.shape and out.dtype == np.uint8
    np.testing.assert_array_equal(out, _apply(image, seed=3))
    assert not np.array_equal(out, _apply(image, seed=4))


def test_whole_card_stays_in_the_crop():
    # każdy z czterech rogów karty ma inny kolor i musi być widoczny po wycięciu
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 0, 255)]
    image = np.full((224, 160, 3), 255, np.uint8)
    for (x, y), color in zip([(0, 0), (120, 0), (120, 184), (0, 184)], colors):
        cv2.rectangle(image, (x, y), (x + 40, y + 40), color, -1)
    for seed in range(30):
        out = _apply(image, seed=seed, tilt=[0, 60]).astype(int)
        for color in colors:
            assert (np.abs(out - color).max(axis=2) < 40).sum() > 20, (seed, color)


def test_card_is_not_mirrored():
    # czerwony lewy górny róg, zielony prawy górny, niebieski prawy dolny: zgodnie z zegarem
    for rotation in range(0, 360, 45):
        p = project(view_homography(SIZE, rotation, 50, 70, 4), CORNERS)[0]
        a, b = p[1] - p[0], p[2] - p[1]
        assert a[0] * b[1] - a[1] * b[0] > 0


def test_missing_backgrounds_are_an_error():
    with pytest.raises(FileNotFoundError):
        _apply(_card(), procedural_prob=0.3, backgrounds_dir="data/brak_takiego_katalogu")


@pytest.mark.parametrize("params", [{"tilt": (0, 90)}, {"distance": (0.5, 2)}, {"box_jitter": 0.5}])
def test_invalid_ranges(params):
    with pytest.raises(ValueError):
        BoxCrop(**params)
