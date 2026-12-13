import json
from datetime import date

import yaml

from cardvision.utils import experiment


def test_run_dir_name_format():
    name = experiment.run_dir_name("E01", "ResNet18 pretrained", 42, date(2026, 12, 13))
    assert name == "2026-12-13_e01_resnet18-pretrained_s42"


def test_create_run_dir_structure(tmp_path):
    run_dir = experiment.create_run_dir("e01", "resnet18", 42, root=tmp_path)
    assert run_dir.is_dir()
    for sub in experiment.RUN_SUBDIRS:
        assert (run_dir / sub).is_dir()


def test_existing_run_dir_is_not_overwritten(tmp_path):
    day = date(2026, 12, 13)
    first = experiment.create_run_dir("e01", "resnet18", 42, root=tmp_path, day=day)
    (first / "marker.txt").write_text("x")
    second = experiment.create_run_dir("e01", "resnet18", 42, root=tmp_path, day=day)
    assert second != first
    assert second.name.endswith("_2")
    assert (first / "marker.txt").exists()


def test_start_run_writes_config_and_environment(tmp_path):
    config = {"model": {"name": "resnet18", "pretrained": True}, "seed": 42, "lr": 1e-3}
    run_dir = experiment.start_run("e01", "resnet18", 42, config, root=tmp_path)

    saved = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved == config

    env = json.loads((run_dir / "environment.json").read_text(encoding="utf-8"))
    for key in ("timestamp", "python", "platform", "packages", "gpu", "git"):
        assert key in env
    assert env["packages"]["torch"] is not None
    assert {"cuda_available", "cuda_version", "gpu_name", "driver_version"} <= env["gpu"].keys()
    assert {"commit", "dirty"} <= env["git"].keys()
