from pathlib import Path

import pytest
import yaml
from ultralytics.cfg import get_cfg

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs" / "detector"
# yolo_corners.yaml dotyczy inferencji, nie treningu
YOLO_CONFIGS = sorted(set(CONFIG_DIR.glob("yolo_*.yaml")) - {CONFIG_DIR / "yolo_corners.yaml"})


def load(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_yolo_configs_exist():
    assert YOLO_CONFIGS


@pytest.mark.parametrize("path", YOLO_CONFIGS, ids=lambda p: p.name)
def test_flips_explicitly_disabled(path):
    # brak klucza oznaczałby domyślne fliplr=0.5 Ultralytics
    aug = load(path)["augment"]
    assert aug["fliplr"] == 0.0
    assert aug["flipud"] == 0.0


@pytest.mark.parametrize("path", YOLO_CONFIGS, ids=lambda p: p.name)
def test_augmentation_within_policy(path):
    aug = load(path)["augment"]
    assert 0.0 <= aug["hsv_h"] <= 0.02
    assert aug["mixup"] == 0.0
    assert aug["cutmix"] == 0.0


@pytest.mark.parametrize("path", YOLO_CONFIGS, ids=lambda p: p.name)
def test_keys_are_valid_ultralytics_args(path):
    cfg = load(path)
    args = {**cfg["train"], **cfg["augment"]}
    # get_cfg odrzuca nieznane klucze i wartości złego typu
    resolved = get_cfg(overrides=args)
    for key, value in args.items():
        assert getattr(resolved, key) == value


@pytest.mark.parametrize("path", YOLO_CONFIGS, ids=lambda p: p.name)
def test_optimizer_is_explicit(path):
    assert load(path)["train"]["optimizer"] != "auto"


def test_variant_s_differs_only_in_weights():
    n, s = load(CONFIG_DIR / "yolo_n.yaml"), load(CONFIG_DIR / "yolo_s.yaml")
    assert n["model"].pop("weights") == "yolo26n.pt"
    assert s["model"].pop("weights") == "yolo26s.pt"
    assert n == s
