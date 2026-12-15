from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from cardvision.preprocessing.quality import (
    WARN_BLUR,
    WARN_DARK,
    QualityConfig,
    assess,
    brightness,
    laplacian_variance,
    sharpness,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _card_crop(seed: int = 0) -> np.ndarray:
    """Wycinek 160x224: jasna karta z ostrymi indeksami i symbolami."""
    rng = np.random.default_rng(seed)
    img = np.full((224, 160, 3), 225, np.uint8)
    cv2.putText(img, "A", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 180), 2)
    cv2.putText(img, "A", (128, 214), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 180), 2)
    for _ in range(6):
        x, y = rng.integers(30, 130), rng.integers(40, 190)
        cv2.circle(img, (int(x), int(y)), 10, (30, 30, 30), -1)
    return img


@pytest.mark.parametrize("sigma", [1, 2, 3])
def test_blurred_image_has_much_lower_sharpness(sigma):
    img = _card_crop()
    blurred = cv2.GaussianBlur(img, (0, 0), sigma)
    assert sharpness(blurred) < 0.5 * sharpness(img)


def test_sharpness_decreases_with_blur_strength():
    img = _card_crop()
    values = [sharpness(cv2.GaussianBlur(img, (0, 0), s)) for s in (0.5, 1, 2, 4)]
    assert values == sorted(values, reverse=True)


def test_uniform_image_has_zero_sharpness():
    assert sharpness(np.full((50, 50, 3), 128, np.uint8)) == 0.0


@pytest.mark.parametrize("factor", [0.5, 0.3, 0.15])
def test_sharpness_does_not_depend_on_brightness(factor):
    """Przyciemniony, ale ostry wycinek nie może wyglądać na rozmyty."""
    img = _card_crop()
    dark = np.round(img * factor).astype(np.uint8)
    assert sharpness(dark) == pytest.approx(sharpness(img), rel=0.1)
    assert not assess(dark, QualityConfig(min_brightness=0)).warnings
    # surowa wariancja laplasjanu spada z kwadratem kontrastu - stąd normalizacja
    assert laplacian_variance(dark) < (factor + 0.05) ** 2 * laplacian_variance(img)


def test_brightness():
    assert brightness(np.full((10, 10, 3), 200, np.uint8)) == pytest.approx(200)
    assert brightness(np.zeros((10, 10), np.uint8)) == 0.0
    img = _card_crop()
    assert brightness((img * 0.3).astype(np.uint8)) < 0.35 * brightness(img)


def test_assess_sharp_card_is_ok():
    report = assess(_card_crop())
    assert report.ok and report.warnings == ()
    assert report.sharpness > 0.12 and report.brightness > 70


def test_assess_warnings():
    img = _card_crop()
    assert assess(cv2.GaussianBlur(img, (0, 0), 3)).warnings == (WARN_BLUR,)
    assert assess((img * 0.25).astype(np.uint8), QualityConfig(min_sharpness=0)).warnings == (WARN_DARK,)
    dark_blurred = (cv2.GaussianBlur(img, (0, 0), 3) * 0.25).astype(np.uint8)
    assert set(assess(dark_blurred).warnings) == {WARN_BLUR, WARN_DARK}
    assert not assess(dark_blurred).ok


def test_config_from_repo_yaml():
    data = yaml.safe_load((REPO_ROOT / "configs" / "pipeline" / "default.yaml").read_text("utf-8"))
    cfg = QualityConfig(**data["quality"])
    assert (cfg.min_sharpness, cfg.min_brightness) == (0.12, 70)


@pytest.mark.parametrize("kwargs", [{"min_sharpness": -1}, {"min_brightness": 300}, {"min_brightness": -5}])
def test_config_rejects_invalid(kwargs):
    with pytest.raises(ValueError):
        QualityConfig(**kwargs)
