from pathlib import Path

import albumentations as A
import numpy as np
import pytest
import yaml

from cardvision.classification.augment import (
    CornerSafeCutout,
    Rotate180,
    build_augmentation,
    load_augmentation,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
AUG_DIR = REPO_ROOT / "configs" / "augmentation"
POLICIES = ["none", "geometric", "photometric", "full", "full_with_flip"]


def _image(seed: int = 0) -> np.ndarray:
    # wymiary wycinka karty 160x224 (szer. x wys.)
    return np.random.default_rng(seed).integers(0, 256, (224, 160, 3), dtype=np.uint8)


@pytest.mark.parametrize("name", POLICIES)
def test_policies_load_and_keep_shape(name):
    aug = load_augmentation(AUG_DIR / f"{name}.yaml", seed=0)
    assert aug.name == name
    for i in range(20):
        out = aug(_image(i))
        assert out.shape == (224, 160, 3) and out.dtype == np.uint8


def test_none_is_identity():
    aug = load_augmentation(AUG_DIR / "none.yaml")
    image = _image()
    assert np.array_equal(aug(image), image)


def _types(name: str) -> list[str]:
    cfg = yaml.safe_load((AUG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    return [t["type"] for t in cfg["transforms"]]


def test_flip_only_in_control_variant():
    for name in ["geometric", "photometric", "full"]:
        assert "HorizontalFlip" not in _types(name)
    # wariant kontrolny E4 ma się różnić od pełnego wyłącznie odbiciem
    full = yaml.safe_load((AUG_DIR / "full.yaml").read_text(encoding="utf-8"))
    flip = yaml.safe_load((AUG_DIR / "full_with_flip.yaml").read_text(encoding="utf-8"))
    assert flip["transforms"][:-1] == full["transforms"]
    assert flip["transforms"][-1]["type"] == "HorizontalFlip"


@pytest.mark.parametrize("name", ["geometric", "full", "full_with_flip"])
def test_geometry_keeps_corner_indices(name):
    # F4-T3: powiększenie i Perspective bez fit_output wypychały indeksy narożne poza kadr
    cfg = yaml.safe_load((AUG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))
    for t in cfg["transforms"]:
        if t["type"] == "Affine":
            assert max(t.get("scale", [1.0])) <= 1.0
        if t["type"] == "Perspective":
            assert t.get("fit_output") is True


@pytest.mark.parametrize("name", ["HorizontalFlip", "VerticalFlip", "Transpose"])
def test_mirror_rejected_without_flag(name):
    with pytest.raises(ValueError, match="allow_mirror"):
        build_augmentation({"transforms": [{"type": name}]})
    build_augmentation({"allow_mirror": True, "transforms": [{"type": name}]})


def test_hue_rejected_without_flag():
    # domyślny hue_shift_limit to ±20, więc pominięcie parametru też musi zostać odrzucone
    with pytest.raises(ValueError, match="allow_hue"):
        build_augmentation({"transforms": [{"type": "HueSaturationValue"}]})
    with pytest.raises(ValueError, match="allow_hue"):
        build_augmentation({"transforms": [{"type": "ColorJitter", "hue": 0.05}]})
    build_augmentation({"transforms": [{"type": "HueSaturationValue", "hue_shift_limit": 0}]})
    build_augmentation({"allow_hue": True, "transforms": [{"type": "HueSaturationValue"}]})


def test_config_errors():
    with pytest.raises(ValueError, match="Nieznane klucze"):
        build_augmentation({"transform": []})
    with pytest.raises(ValueError, match="type"):
        build_augmentation({"transforms": [{"p": 0.5}]})
    with pytest.raises(ValueError, match="Nieznana transformacja"):
        build_augmentation({"transforms": [{"type": "NieMaTakiej"}]})
    with pytest.raises(ValueError, match="Nieznana transformacja"):
        build_augmentation({"transforms": [{"type": "Compose"}]})
    with pytest.raises(ValueError, match="border_mode"):
        build_augmentation({"transforms": [{"type": "Affine", "border_mode": "mirror"}]})


def test_border_mode_name_mapped():
    import cv2
    aug = build_augmentation({"transforms": [{"type": "Affine", "border_mode": "replicate"}]})
    assert aug.compose.transforms[0].border_mode == cv2.BORDER_REPLICATE


def test_rotate180_is_rot90_twice():
    image = _image()
    out = Rotate180(p=1.0)(image=image)["image"]
    assert np.array_equal(out, np.rot90(image, 2))
    assert out.flags["C_CONTIGUOUS"]


def test_cutout_keeps_corners():
    t = CornerSafeCutout(num_holes=(3, 3), hole_size=(0.1, 0.18), corner=(0.30, 0.25), p=1.0)
    t.set_random_seed(0)
    cw, ch = int(0.30 * 160), int(0.25 * 224)
    changed_any = False
    for i in range(200):
        image = _image(i)
        out = t(image=image)["image"]
        for ys, xs in [(slice(0, ch), slice(0, cw)), (slice(0, ch), slice(160 - cw, 160)),
                       (slice(224 - ch, 224), slice(0, cw)),
                       (slice(224 - ch, 224), slice(160 - cw, 160))]:
            assert np.array_equal(out[ys, xs], image[ys, xs])
        changed_any |= not np.array_equal(out, image)
    assert changed_any


def test_cutout_area_limit():
    t = CornerSafeCutout(num_holes=(1, 3), hole_size=(0.08, 0.18), p=1.0)
    t.set_random_seed(1)
    for i in range(200):
        holes = t.get_params_dependent_on_data({"shape": (224, 160, 3)}, {})["holes"]
        area = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1, _ in holes)
        assert 1 <= len(holes) <= 3
        assert area <= 0.10 * 224 * 160


def test_cutout_validation():
    with pytest.raises(ValueError):
        CornerSafeCutout(num_holes=(0, 2))
    with pytest.raises(ValueError):
        CornerSafeCutout(hole_size=(0.2, 0.1))
    with pytest.raises(ValueError):
        CornerSafeCutout(corner=(0.6, 0.2))


def test_same_seed_same_result():
    images = [_image(i) for i in range(10)]
    a = load_augmentation(AUG_DIR / "full.yaml", seed=7)
    b = load_augmentation(AUG_DIR / "full.yaml", seed=7)
    assert all(np.array_equal(a(x), b(x)) for x in images)

    c = load_augmentation(AUG_DIR / "full.yaml", seed=8)
    assert not all(np.array_equal(a(x), c(x)) for x in images)


def test_set_seed_resets_sequence():
    aug = load_augmentation(AUG_DIR / "full.yaml", seed=3)
    image = _image()
    first = [aug(image) for _ in range(5)]
    aug.set_seed(3)
    assert all(np.array_equal(f, aug(image)) for f in first)


def test_works_as_dataset_transform():
    # interfejs zgodny z CardDataset.transform: obraz RGB uint8 -> obraz RGB uint8
    aug = build_augmentation({"transforms": [{"type": "Rotate180", "p": 1.0}]})
    assert isinstance(aug.compose, A.Compose)
    assert np.array_equal(aug(_image()), np.rot90(_image(), 2))
