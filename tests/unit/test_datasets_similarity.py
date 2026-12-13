import numpy as np
import pytest
from PIL import Image, ImageDraw

from cardvision.datasets.similarity import load_thumbnail, pixel_distance, verify_pairs


def _card(symbol_color, shift: int = 0) -> np.ndarray:
    """Biała karta z małym symbolem - różnica dotyczy kilku procent powierzchni."""
    img = Image.new("RGB", (112, 112), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((10 + shift, 10, 22 + shift, 22), fill=symbol_color)
    return np.asarray(img)


def test_identical_images_have_zero_distance():
    a = _card("black")
    assert pixel_distance(a, a.copy()) == 0.0


def test_small_local_difference_is_detected():
    # symbol zajmuje ok. 1,2% obrazu - średnia różnica jest mała, 99. percentyl duży
    a, b = _card("black"), _card("red")
    mean_diff = np.abs(a.astype(int) - b.astype(int)).max(axis=2).mean()
    assert mean_diff < 5
    assert pixel_distance(a, b) > 200


def test_recompressed_copy_stays_close(tmp_path):
    rng = np.random.default_rng(0)
    base = Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)).resize((224, 224))
    base.save(tmp_path / "a.png")
    base.save(tmp_path / "b.jpg", quality=85)
    a = load_thumbnail(tmp_path / "a.png", 112)
    b = load_thumbnail(tmp_path / "b.jpg", 112)
    assert a.shape == (112, 112, 3)
    assert pixel_distance(a, b) < 30


def test_pixel_distance_rejects_different_shapes():
    with pytest.raises(ValueError):
        pixel_distance(np.zeros((4, 4, 3), np.uint8), np.zeros((5, 5, 3), np.uint8))


def test_verify_pairs_mirror_matches_flipped_copy():
    a = _card("black")
    flipped = a[:, ::-1].copy()
    thumbs = {0: a, 1: flipped}
    plain = verify_pairs([(0, 1, 3)], thumbs)
    mirrored = verify_pairs([(0, 1, 3)], thumbs, mirror=True)
    assert plain[0][3] > 200
    assert mirrored == [(0, 1, 3, 0.0)]
