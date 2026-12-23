from pathlib import Path

import cv2
import numpy as np
import pytest

from cardvision.synth.backgrounds import BackgroundPool, procedural_background
from cardvision.synth.cards import (
    CARD_SIZE,
    CardSample,
    card_mask,
    dark_edge_fraction,
    rounded_rect_outline,
    to_card_aspect,
)
from cardvision.synth.distractors import DISTRACTOR_KINDS, MOTIFS, distractor_image, pattern_image
from cardvision.synth.compose import (
    FanConfig,
    PhotometricConfig,
    SceneComposer,
    SynthConfig,
    adjust_photometric,
    background_region,
    camera_homography,
    project,
)


def white_card(_sample=None) -> np.ndarray:
    card = np.full((CARD_SIZE[1], CARD_SIZE[0], 3), 255, np.uint8)
    cv2.putText(card, "7", (60, 170), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 0), 6)
    return card


def make_composer(**overrides) -> SceneComposer:
    cfg = SynthConfig.from_dict({"image_size": 320, **overrides})
    samples = [CardSample(Path(f"c{i}.png"), "7S", "classification") for i in range(3)]
    return SceneComposer(cfg, [], samples, BackgroundPool([], cfg.image_size, 1.0), white_card)


def test_outline_spans_card_rectangle():
    pts = rounded_rect_outline((200, 280), radius=12)
    assert np.allclose(pts.min(axis=0), (0, 0))
    assert np.allclose(pts.max(axis=0), (200, 280))


def test_card_mask_cuts_corners():
    mask = card_mask((200, 280), radius=20)
    assert mask[140, 100] == pytest.approx(1.0)
    assert mask[0, 0] == pytest.approx(0.0)
    assert mask[0, 100] > 0.4  # brzeg prostej krawędzi należy do karty


def test_to_card_aspect():
    assert to_card_aspect(np.zeros((224, 224, 3), np.uint8)).shape == (CARD_SIZE[1], CARD_SIZE[0], 3)


def test_camera_without_tilt_is_identity():
    assert np.allclose(camera_homography(640, 1.5, 0.0, 0.0), np.eye(3))


def test_tilt_shrinks_far_side():
    h = camera_homography(640, 1.5, 45.0, 0.0)
    pts, w = project(h, np.array([[200.0, 100.0], [440.0, 100.0], [200.0, 540.0], [440.0, 540.0]]))
    assert (w > 0).all()
    top, bottom = pts[1, 0] - pts[0, 0], pts[3, 0] - pts[2, 0]
    assert top != pytest.approx(bottom, rel=0.05)


@pytest.mark.parametrize("direction, near", [(0, (0, -1)), (90, (1, 0)), (180, (0, 1)), (270, (-1, 0))])
def test_direction_moves_the_near_side(direction, near):
    for roll in (0, 130):
        h = camera_homography(640, 0.75, 40.0, roll, direction)
        ends = 320 + np.array([near, np.negative(near)]) * 200.0
        table, _ = project(np.linalg.inv(h), ends)
        _, w = project(h, table)
        assert 0 < w[0] < w[1]


def test_scenes_have_all_directions_and_no_horizon():
    composer = make_composer(focal=[0.7, 1.6], any_direction=True, cards_per_scene=[1, 1])
    scenes = [composer.compose(seed) for seed in range(40)]
    assert {int(s.params["direction_deg"] // 90) for s in scenes} == {0, 1, 2, 3}
    frame = np.array([[0.0, 0.0], [320.0, 0.0], [320.0, 320.0], [0.0, 320.0]])
    for s in scenes:
        h = camera_homography(320, s.params["focal"], s.tilt_deg, s.roll_deg, s.params["direction_deg"])
        _, w = project(np.linalg.inv(h), frame)
        assert (w > 0).all()


def test_background_covers_visible_table():
    assert background_region(np.eye(3), 640) == pytest.approx((0, 0, 640))
    h_inv = np.linalg.inv(camera_homography(640, 1.5, 60.0, 30.0))
    x0, y0, side = background_region(h_inv, 640)
    assert 640 < side <= 4 * 640
    frame = np.array([[0.0, 0.0], [640.0, 0.0], [640.0, 640.0], [0.0, 640.0]])
    corners, _ = project(h_inv, frame)
    # narożniki kadru w granicy zasięgu tła (bliższa strona stołu) muszą być pokryte
    near = (np.abs(corners - 320) <= 2 * 640).all(axis=1)
    assert near.any()
    eps = 1e-6
    inside = (corners >= (x0 - eps, y0 - eps)) & (corners <= (x0 + side + eps, y0 + side + eps))
    assert inside[near].all()


def test_bbox_matches_rendered_mask():
    composer = make_composer()
    rng = np.random.default_rng(3)
    h_cam = camera_homography(320, 1.5, 40.0, 25.0)
    placed = 0
    while placed < 10:
        trial = composer._try_place(rng, h_cam, np.linalg.inv(h_cam))
        if trial is None:
            continue
        h_card, outline = trial[0], trial[1]
        alpha = cv2.warpPerspective(composer.mask, h_card, (320, 320), flags=cv2.INTER_LINEAR)
        ys, xs = np.nonzero(alpha > 0.5)
        x0, y0 = outline.min(axis=0)
        x1, y1 = outline.max(axis=0)
        # ramka z obrysu a ramka z wyrenderowanej maski: różnica tylko z rasteryzacji
        assert abs(xs.min() - x0) <= 1.5 and abs(xs.max() - x1) <= 1.5
        assert abs(ys.min() - y0) <= 1.5 and abs(ys.max() - y1) <= 1.5
        placed += 1


def test_single_card_scene_label_matches_bbox():
    scene = make_composer(cards_per_scene=[1, 1]).compose(seed=5)
    assert len(scene.cards) == 1
    cls, cx, cy, w, h = (float(v) for v in scene.yolo_lines().split())
    x0, y0, x1, y1 = scene.cards[0].bbox
    assert cls == 0
    assert cx == pytest.approx((x0 + x1) / 2 / 320, abs=1e-5)
    assert w == pytest.approx((x1 - x0) / 320, abs=1e-5)
    assert all(0 <= v <= 1 for v in (cx, cy, w, h))


def test_same_seed_same_scene():
    composer = make_composer()
    a, b = composer.compose(seed=11), composer.compose(seed=11)
    assert np.array_equal(a.image, b.image)
    assert a.meta() == b.meta()
    assert not np.array_equal(a.image, composer.compose(seed=12).image)


def test_occlusion_limit_respected():
    composer = make_composer(cards_per_scene=[10, 10], card_height=[0.3, 0.4], max_occlusion=0.3)
    for seed in range(5):
        for card in composer.compose(seed).cards:
            assert card.visible >= 0.7


def test_empty_scene_has_distractors_and_no_labels():
    composer = make_composer(empty_prob=1.0, distractors={"prob": 0.01, "count": [2, 2]})
    scene = composer.compose(seed=4)
    assert scene.cards == [] and scene.yolo_lines() == ""
    assert scene.distractors
    assert scene.meta()["distractors"][0]["kind"] in DISTRACTOR_KINDS


def test_distractors_are_not_labelled():
    composer = make_composer(cards_per_scene=[2, 2], distractors={"prob": 1.0})
    scene = composer.compose(seed=2)
    assert scene.distractors
    assert len(scene.yolo_lines().splitlines()) == len(scene.cards)


@pytest.mark.parametrize("kind", DISTRACTOR_KINDS)
def test_distractor_image(kind):
    photo = np.full((90, 60, 3), 120, np.uint8)
    for seed in range(5):
        img, name = distractor_image(np.random.default_rng(seed), 1.6, kind, photo)
        assert img.shape == (280, 175, 3) and img.dtype == np.uint8 and name == kind


def test_photo_distractor_needs_photo():
    with pytest.raises(ValueError):
        distractor_image(np.random.default_rng(0), 1.5, "photo")


def test_pattern_background():
    pool = BackgroundPool([], 64, 1.0, pattern_prob=1.0)
    img, name = pool.sample(np.random.default_rng(0), extent=2.0)
    assert img.shape == (128, 128, 3) and name == "procedural:pattern"
    assert img.std() > 5
    assert pattern_image(np.random.default_rng(1), 50, 30, 10).shape == (30, 50, 3)
    assert "diamond" not in MOTIFS and "heart" not in MOTIFS


def test_dark_edge_fraction_detects_background_strip():
    card = white_card()
    assert dark_edge_fraction(card) == 0.0
    with_strip = card.copy()
    with_strip[:, :12] = 30  # pas tła wzdłuż lewej krawędzi
    assert dark_edge_fraction(with_strip) > 0.9


def test_photometric_without_ranges_keeps_image():
    image = np.random.default_rng(0).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    cfg = PhotometricConfig(brightness=0, contrast=0, temperature=0, noise_std=(0, 0))
    out, _ = adjust_photometric(image, np.random.default_rng(1), cfg)
    assert np.abs(out.astype(int) - image.astype(int)).max() <= 1


@pytest.mark.parametrize("kind", ["flat", "gradient", "blotches"])
def test_procedural_background(kind):
    img, name = procedural_background(np.random.default_rng(0), 64, kind)
    assert img.shape == (64, 64, 3) and img.dtype == np.uint8 and name == kind


@pytest.mark.parametrize("bad", [
    {"cards_per_scene": [3, 1]},
    {"tilt_deg": [0, 90]},
    {"max_occlusion": 1.0},
    {"card_height": [0.5, 0.2]},
    {"empty_prob": 1.5},
    {"distractors": {"prob": 2}},
    {"distractors": {"count": [0, 2]}},
])
def test_config_rejects_invalid(bad):
    with pytest.raises(ValueError):
        SynthConfig.from_dict(bad)


def test_config_file_loads():
    root = Path(__file__).resolve().parents[2]
    cfg = SynthConfig.from_yaml(root / "configs" / "data" / "synthetic.yaml")
    assert cfg.tilt_deg == (0.0, 60.0)
    assert cfg.shadow.offset[0] < cfg.shadow.offset[1]


def test_fan_cards_overlap_and_stay_in_frame():
    composer = make_composer(fan={"prob": 1.0, "count": (4, 4)}, cards_per_scene=(1, 1),
                             max_occlusion=0.75, tilt_deg=(0, 20))
    scenes = [composer.compose(seed) for seed in range(6)]
    fans = [s for s in scenes if len(s.cards) > 1]
    assert fans
    for scene in fans:
        assert any(c.visible < 0.9 for c in scene.cards)
        assert all(c.visible >= 0.24 for c in scene.cards)
        assert all(0 <= v <= scene.image.shape[0] for c in scene.cards for v in c.bbox)


@pytest.mark.parametrize("bad", [{"prob": 1.5}, {"count": (1, 3)}, {"count": (5, 3)}])
def test_fan_config_rejects_invalid(bad):
    with pytest.raises(ValueError):
        FanConfig(**bad)
