import numpy as np
import pytest
from PIL import Image

from cardvision.datasets.hashing import find_pairs, group_pairs, phash, phash_variants


def _pattern(seed: int, size: int = 128) -> Image.Image:
    """Losowa, gładka plama - pHash potrzebuje struktury niskoczęstotliwościowej."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 256, size=(8, 8, 3), dtype=np.uint8)
    return Image.fromarray(small).resize((size, size), Image.Resampling.BICUBIC)


def test_identical_images_have_distance_zero():
    a, b = _pattern(1), _pattern(1)
    assert phash(a) == phash(b)


def test_resized_copy_is_near_duplicate():
    img = _pattern(2)
    copy = img.resize((96, 96)).resize((128, 128))
    assert find_pairs([phash(img), phash(copy)], max_distance=4) != []


def test_different_images_are_far_apart():
    hashes = [phash(_pattern(s)) for s in range(10, 20)]
    assert find_pairs(hashes, max_distance=4) == []


def test_mirrored_copy_found_only_through_variant():
    img = _pattern(3)
    mirrored = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    orig = [phash(img), phash(mirrored)]
    variants = [phash_variants(img)["flip"], phash_variants(mirrored)["flip"]]

    assert find_pairs(orig, max_distance=4) == []
    found = {(i, j) for i, j, _ in find_pairs(orig, variants, max_distance=4)}
    assert found == {(0, 1), (1, 0)}


def test_find_pairs_self_mode_returns_upper_triangle_only():
    pairs = find_pairs([5, 5, 5], max_distance=0)
    assert pairs == [(0, 1, 0), (0, 2, 0), (1, 2, 0)]


def test_find_pairs_reports_hamming_distance():
    assert find_pairs([0b0000, 0b0111], max_distance=3) == [(0, 1, 3)]
    assert find_pairs([0b0000, 0b0111], max_distance=2) == []


def test_find_pairs_chunking_does_not_change_result():
    rng = np.random.default_rng(0)
    hashes = rng.integers(0, 2**16, size=300, dtype=np.uint64)
    assert find_pairs(hashes, max_distance=3, chunk=7) == find_pairs(hashes, max_distance=3)


def test_find_pairs_rejects_lists_of_different_length():
    with pytest.raises(ValueError):
        find_pairs([1, 2], [1], max_distance=0)


def test_group_pairs_builds_connected_components():
    groups = group_pairs(6, [(0, 1, 0), (1, 2, 3), (4, 5, 1)])
    assert groups.tolist() == [0, 0, 0, 1, 2, 2]


def test_group_pairs_without_pairs_gives_singletons():
    assert group_pairs(3, []).tolist() == [0, 1, 2]
