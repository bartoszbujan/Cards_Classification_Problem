import copy
from dataclasses import replace

import pytest
import torch
import yaml

from cardvision.classification.models import build_model
from cardvision.config import ConfigError, build_pipeline, load_config, parse_config
from cardvision.detection.contour import ContourConfig, ContourDetector
from cardvision.detection.yolo import YoloConfig
from cardvision.geometry.segment import SegmentConfig
from cardvision.pipeline.card_pipeline import PipelineConfig
from cardvision.utils.experiment import REPO_ROOT

DEFAULT = REPO_ROOT / "configs" / "pipeline" / "default.yaml"


@pytest.fixture
def data():
    return yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))


@pytest.fixture
def weights(tmp_path):
    cfg = {"model": {"name": "simple_cnn", "channels": [4, 8]}}
    path = tmp_path / "m.pt"
    torch.save({"model": build_model(cfg["model"]).state_dict(), "config": cfg}, path)
    return str(path)


def test_default_config():
    cfg = load_config("configs/pipeline/default.yaml")
    assert cfg.detector == "yolo_corners" and isinstance(cfg.detector_config, YoloConfig)
    assert cfg.classifier == "resnet18"
    # wartości domyślne w kodzie i w pliku nie mogą się rozjechać
    assert replace(cfg.pipeline, decision=None) == PipelineConfig()
    # próg i temperatura nie mają wartości domyślnych w kodzie, bo zależą od wag
    assert cfg.pipeline.decision is not None and cfg.temperature != 1


def test_detector_switched_by_name_only(data, weights):
    data["detector"]["name"] = "contour"
    data["classifier"] = {"name": "simple_cnn", "weights": weights}
    data["device"] = "cpu"
    cfg = parse_config(data)
    assert isinstance(cfg.detector_config, ContourConfig)
    pipeline = build_pipeline(cfg)
    assert isinstance(pipeline.detector, ContourDetector)
    assert pipeline.classifier.device.type == "cpu"


def test_custom_detector_file_and_device(data, tmp_path):
    path = tmp_path / "yolo.yaml"
    path.write_text("weights: x.pt\nconf: 0.5\n", encoding="utf-8")
    data["detector"]["config"] = str(path)
    data["device"] = "cpu"
    cfg = parse_config(data)
    assert cfg.detector_config.conf == 0.5 and cfg.detector_config.device == "cpu"


def test_partial_segment_filters_keep_crop_limits():
    cfg = SegmentConfig.from_dict({"contour": {"filters": {"min_area": 0.3}}})
    assert (cfg.contour.filters.min_area, cfg.contour.filters.max_area) == (0.3, 0.95)


def test_optional_sections_have_defaults(data):
    cfg = parse_config({k: data[k] for k in ("detector", "classifier")})
    assert cfg.pipeline == PipelineConfig()


@pytest.mark.parametrize("keys, value, match", [
    (("detektor",), {}, "detektor"),
    (("detector",), None, "detector"),
    (("detector", "name"), "yolo9000", "yolo9000"),
    (("detector", "nmae"), "yolo", "nmae"),
    (("classifier", "name"), "vgg", "vgg"),
    (("classifier", "weights"), None, "weights"),
    (("decision",), {"threshold": 1.5}, "threshold"),
    (("decision",), {"threshold": 0.9, "measure": "entropia"}, "miara"),
    (("classifier", "temperature"), 0, "temperature"),
    (("classifier", "temperature"), "0.5", "temperature"),
    (("geometry", "enabled"), "nie", "geometry.enabled"),
    (("geometry", "rectfy"), {}, "rectfy"),
    (("geometry", "segment", "marign"), 0.1, "geometry.segment.*marign"),
    (("geometry", "segment", "contour", "filters", "x"), 1, "geometry.segment"),
    (("geometry", "corners", "approx_eps"), 2, "geometry.corners"),
    (("geometry", "rectify", "sizee"), [1, 1], "geometry.rectify.*sizee"),
    (("quality", "min_brightness"), 300, "quality"),
    (("quality",), 5, "quality"),
    (("checks", "max_overlap"), 2, "checks"),
    (("top_k",), 0, "top_k"),
    (("top_k",), 1, "top_k.*decision"),
    (("top_k",), "3", "top_k"),
    (("device",), 0, "device"),
])
def test_errors_name_the_section(data, keys, value, match):
    bad = copy.deepcopy(data)
    node = bad
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    with pytest.raises(ConfigError, match=match):
        parse_config(bad)


def test_bad_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="konfiguracji"):
        load_config(tmp_path / "brak.yaml")
    for text in ("", "a: [1", "- 1"):
        path = tmp_path / "zly.yaml"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ConfigError):
            load_config(path)


def test_unknown_key_in_detector_file(data, tmp_path):
    path = tmp_path / "yolo.yaml"
    path.write_text("weights: x.pt\nconff: 0.5\n", encoding="utf-8")
    data["detector"]["config"] = str(path)
    with pytest.raises(ConfigError, match="conff"):
        parse_config(data)


def test_classifier_name_must_match_weights(data, weights):
    data["classifier"]["weights"] = weights
    data["device"] = "cpu"
    with pytest.raises(ConfigError, match="simple_cnn"):
        build_pipeline(parse_config(data))
