from pathlib import Path

import pytest
import yaml

from cardvision.detection import train_yolo as ty
from cardvision.labels import CARDS

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "detector" / "yolo_n.yaml"


def make_dirs(root: Path) -> dict:
    for split in ("train", "val", "test"):
        (root / "real" / "images" / split).mkdir(parents=True)
    (root / "synth" / "images").mkdir(parents=True)
    return {"data": {"real": str(root / "real"), "synthetic": [str(root / "synth")]}}


def test_dataset_yaml_mixes_only_train(tmp_path):
    cfg = make_dirs(tmp_path)
    data = yaml.safe_load(ty.write_dataset_yaml(cfg, tmp_path).read_text(encoding="utf-8"))
    assert len(data["train"]) == 2
    assert data["train"][1].endswith("synth/images")
    # sceny syntetyczne nigdy w walidacji ani teście
    assert "synth" not in data["val"] and "synth" not in data["test"]
    assert data["nc"] == 1 and data["names"] == ["card"]


def test_dataset_yaml_with_card_classes(tmp_path):
    cfg = make_dirs(tmp_path)
    cfg["data"]["classes"] = "cards"
    data = yaml.safe_load(ty.write_dataset_yaml(cfg, tmp_path).read_text(encoding="utf-8"))
    assert data["nc"] == 52 and data["names"] == list(CARDS)
    cfg["data"]["classes"] = "inne"
    with pytest.raises(ValueError):
        ty.write_dataset_yaml(cfg, tmp_path)


def test_dataset_yaml_without_synthetic(tmp_path):
    cfg = make_dirs(tmp_path)
    cfg["data"]["synthetic"] = []
    data = yaml.safe_load(ty.write_dataset_yaml(cfg, tmp_path).read_text(encoding="utf-8"))
    assert len(data["train"]) == 1


def test_dataset_yaml_missing_dir(tmp_path):
    cfg = make_dirs(tmp_path)
    cfg["data"]["synthetic"] = [str(tmp_path / "brak")]
    with pytest.raises(FileNotFoundError):
        ty.write_dataset_yaml(cfg, tmp_path)


def test_albumentations_from_config_without_togray():
    with CONFIG.open(encoding="utf-8") as f:
        specs = yaml.safe_load(f)["albumentations"]
    transforms = ty.build_albumentations(specs)
    names = [type(t).__name__ for t in transforms]
    assert "ToGray" not in names
    assert names == ["Blur", "MedianBlur", "CLAHE"]
    assert all(t.p == pytest.approx(0.01) for t in transforms)


def test_albumentations_none_keeps_library_defaults():
    assert ty.build_albumentations(None) is None


def test_albumentations_unknown_name():
    with pytest.raises(ValueError):
        ty.build_albumentations([{"name": "NieMaTakiego", "p": 0.1}])


def test_pretrained_path_goes_to_models():
    assert ty.pretrained_path("yolo26n.pt") == ty.PRETRAINED_DIR / "yolo26n.pt"


def test_version_mismatch_rejected():
    with pytest.raises(RuntimeError):
        ty.check_version({"model": {"ultralytics_version": "0.0.1"}})


def test_summarize_picks_best_fitness():
    def row(epoch, m50, m5095):
        return {"epoch": epoch, "metrics/precision(B)": 0.9, "metrics/recall(B)": 0.8,
                "metrics/mAP50(B)": m50, "metrics/mAP50-95(B)": m5095}

    # epoka 2 ma wyższe mAP50, ale fitness waży mAP50-95 0,9
    summary = ty.summarize([row(1, 0.90, 0.70), row(2, 0.95, 0.60), row(3, 0.80, 0.50)])
    assert summary["best_epoch"] == 1
    assert summary["epochs_run"] == 3
    assert summary["best_epoch_metrics"]["mAP50-95"] == 0.70


def test_dataset_yaml_with_corners(tmp_path):
    cfg = make_dirs(tmp_path)
    (tmp_path / "scenes" / "images").mkdir(parents=True)
    cfg["data"]["val_synthetic"] = [str(tmp_path / "scenes")]
    cfg["keypoints"] = {"shape": [4, 2], "sigma": 0.05}
    data = yaml.safe_load(ty.write_dataset_yaml(cfg, tmp_path).read_text(encoding="utf-8"))
    assert data["kpt_shape"] == [4, 2] and data["kpt_oks_sigmas"] == [0.05] * 4
    assert len(data["val"]) == 2 and data["val"][1].endswith("scenes/images")


def test_summarize_adds_corner_metric():
    def row(epoch, box, corners):
        return {"epoch": epoch, "metrics/precision(B)": 0.9, "metrics/recall(B)": 0.8,
                "metrics/mAP50(B)": 0.9, "metrics/mAP50-95(B)": box,
                "metrics/mAP50(P)": 0.9, "metrics/mAP50-95(P)": corners}

    summary = ty.summarize([row(1, 0.80, 0.30), row(2, 0.78, 0.60)])
    assert summary["best_epoch"] == 2
    assert summary["best_epoch_metrics"]["corners_mAP50-95"] == 0.60
