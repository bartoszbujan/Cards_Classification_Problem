import importlib.util

import cv2
import numpy as np
import pandas as pd
import pytest

from cardvision.evaluation import plots
from cardvision.evaluation.robustness import (color_cast, darken, first_level, tilt_homography, warp_photo,
                                              warp_points)
from cardvision.geometry.pose import card_pose
from cardvision.preprocessing.enhance import clahe, white_balance
from cardvision.utils.experiment import REPO_ROOT

SIZE, FOCAL = (600, 800), 600.0
# karta 63x88 widziana dokładnie z góry na środku kadru
CARD = np.array([[[237, 312], [363, 312], [363, 488], [237, 488]]], float)


@pytest.fixture(scope="module")
def script():
    scripts = REPO_ROOT / "scripts"
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(scripts))
        spec = importlib.util.spec_from_file_location("evaluate_robustness", scripts / "evaluate_robustness.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("direction", [0, 90])
@pytest.mark.parametrize("tilt", [0, 25, 60, 80])
def test_simulated_tilt_matches_pose_estimate(tilt, direction):
    moved = warp_points(tilt_homography(SIZE, FOCAL, tilt, direction, CARD), CARD)
    assert card_pose(moved[0], SIZE, FOCAL, (63, 88)).camera_tilt == pytest.approx(tilt, abs=1.0)


def test_tilted_cards_stay_in_frame():
    corners = np.array([[[20, 20], [580, 20], [580, 780], [20, 780]]], float)
    moved = warp_points(tilt_homography(SIZE, FOCAL, 70, 0, corners), corners)
    assert moved.min() >= 0 and (moved <= np.array(SIZE)).all()


def test_warped_photo_agrees_with_points():
    image = np.zeros((800, 600, 3), np.uint8)
    cv2.fillPoly(image, [CARD[0].astype(int)], (255, 255, 255))
    matrix = tilt_homography(SIZE, FOCAL, 50, 0, CARD)
    ys, xs = np.nonzero(warp_photo(image, matrix, 50, 0)[..., 0] > 128)
    moved = warp_points(matrix, CARD)[0]
    assert [xs.min(), ys.min(), xs.max(), ys.max()] == pytest.approx([*moved.min(0), *moved.max(0)], abs=2)


def test_darken_and_cast():
    image = np.full((50, 50, 3), 200, np.uint8)
    means = [darken(image, 1 / e).mean() for e in (1, 4, 16)]
    assert means == sorted(means, reverse=True)
    assert (darken(image, 0.25, 3) == darken(image, 0.25, 3)).all()
    b, _, r = color_cast(image, 3, warm=True)[0, 0]
    assert b < r == 200
    assert color_cast(image, 3, warm=False)[0, 0].tolist() == [r, color_cast(image, 3, True)[0, 0, 1], b]


def test_white_balance_removes_cast():
    image = np.full((160, 160, 3), 30, np.uint8)
    image[40:120, 40:120] = 220
    restored = white_balance(color_cast(image, 3, warm=True))
    assert np.ptp(restored[80, 80].astype(int)) <= 1


def test_clahe_raises_contrast_and_keeps_gray():
    image = np.repeat(np.tile(np.linspace(90, 110, 256), (256, 1)).astype(np.uint8)[..., None], 3, axis=2)
    out = clahe(image)
    assert out.std() > image.std() and np.ptp(out.astype(int), axis=2).max() <= 2


def test_first_level():
    assert first_level([1, 2, 3], [0.95, 0.9, 0.5], 0.9) == 3
    assert first_level([1, 2], [1.0, 0.95], 0.9) is None
    assert first_level([1, 2], [0.0, 0.02], 0.01, below=False) == 2


def test_summary_row_separates_rank_and_suit(script):
    rows = pd.DataFrame({"true": ["AS", "10H", "KD", "2C"], "pred": ["AS", "10D", "QD", None],
                         "status": ["pewna", "pewna", "niepewna", None]})
    s = script.summary_row(rows)
    assert (s["correct"], s["wrong"], s["rejected"], s["missed"]) == (1, 1, 1, 1)
    assert s["recall"] == 0.75
    assert (s["rank_accuracy"], s["suit_accuracy"]) == pytest.approx((2 / 3, 2 / 3))


def test_level_plot_is_saved(tmp_path):
    files = plots.levels([{"label": "x", "levels": ["a", "b"], "values": [[100, 50], [90, 80]]}], ["A", "B"], "y",
                         90, tmp_path / "p")
    assert all(f.stat().st_size > 0 for f in files)
