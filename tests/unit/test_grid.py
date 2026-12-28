import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from cardvision.classification.train import expand_config
from cardvision.utils.experiment import start_run
from cardvision.utils.grid import apply_overrides, find_completed, load_definition, plan_runs

REPO_ROOT = Path(__file__).resolve().parents[2]
RESNET = "configs/classifier/resnet18.yaml"


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location(
        "run_experiment", REPO_ROOT / "scripts" / "run_experiment.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _definition(**changes):
    return {"experiment": "e01", "base": RESNET, "seeds": [1, 2],
            "variants": [{"name": "a"}, {"name": "b", "set": {"training.batch_size": 32}}],
            **changes}


def _write(path: Path, definition) -> Path:
    path.write_text(yaml.safe_dump(definition), encoding="utf-8")
    return path


def _finish(run_dir: Path) -> Path:
    (run_dir / "metrics" / "summary.json").write_text(json.dumps({"val_acc": 0.5}))
    return run_dir


def test_overrides_leave_base_untouched():
    base = {"input": {"size": [160, 224]}, "training": {"optimizer": {"lr": 1e-4}}}
    out = apply_overrides(base, {"input.size": [91, 128], "training.optimizer.lr": 0.1})
    assert out == {"input": {"size": [91, 128]}, "training": {"optimizer": {"lr": 0.1}}}
    assert base["input"]["size"] == [160, 224] and base["training"]["optimizer"]["lr"] == 1e-4


@pytest.mark.parametrize("key", ["input.sise", "inptu.size", "input.size.w", "size"])
def test_misspelled_override_is_an_error(key):
    with pytest.raises(ValueError, match="Nieznany parametr"):
        apply_overrides({"input": {"size": [160, 224]}}, {key: 1})


def test_optional_key_missing_from_base_is_allowed():
    out = apply_overrides({"input": {}}, {"input.target": "rank", "loss.rank_weight": 2.0})
    assert out == {"input": {"target": "rank"}, "loss": {"rank_weight": 2.0}}


@pytest.mark.parametrize("changes, message", [
    ({"seed": [1]}, "Nieznane klucze"),
    ({"seeds": []}, "seeds"),
    ({"seeds": [1, 1]}, "Powtórzone ziarna"),
    ({"base": None}, "bazowej"),
    ({"evaluate": [{"split": "test", "file": "x.json"}]}, "Nieznane klucze"),
    ({"evaluate": [{"split_file": "x.json"}]}, "split"),
    ({"variants": [{"name": "a", "sets": {}}]}, "Nieznane klucze"),
    ({"variants": [{"name": "a b"}, {"name": "A-b"}]}, "Powtórzone nazwy"),
])
def test_invalid_definition(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        load_definition(_write(tmp_path / "e.yaml", _definition(**changes)))


def test_plan_covers_grid_seed_by_seed():
    runs = plan_runs(_definition(), epochs=3)
    assert [(r.variant, r.seed) for r in runs] == [("a", 1), ("b", 1), ("a", 2), ("b", 2)]
    assert [r.config["training"]["seed"] for r in runs] == [1, 1, 2, 2]
    assert [r.config["training"]["batch_size"] for r in runs] == [64, 32, 64, 32]
    assert all(r.config["training"]["epochs"] == 3 for r in runs)


def test_find_completed(tmp_path):
    config = expand_config(plan_runs(_definition())[0].config)
    run_dir = start_run("e01", "a", 1, config, root=tmp_path)
    assert find_completed(config, ["e01"], tmp_path) is None   # przerwany przebieg

    _finish(run_dir)
    assert find_completed(config, ["e01"], tmp_path) == run_dir
    # wspólny punkt odniesienia tylko z jawnie wskazanego eksperymentu
    assert find_completed(config, ["e02"], tmp_path) is None
    assert find_completed(config, ["e02", "e01"], tmp_path) == run_dir

    shorter = expand_config(plan_runs(_definition(), epochs=1)[0].config)
    assert find_completed(shorter, ["e01"], tmp_path) is None


def test_script_resumes_after_failure(tmp_path, script, monkeypatch, capsys):
    calls, broken = [], {("b", 1)}

    def fake_train(cfg, experiment, variant, root=None, device=None):
        seed = cfg["training"]["seed"]
        calls.append((variant, seed))
        run_dir = start_run(experiment, variant, seed, expand_config(cfg), root)
        if (variant, seed) in broken:
            raise RuntimeError("brak pamięci")
        return _finish(run_dir), {"val_acc": 0.5, "train_time_s": 1.0}

    monkeypatch.setattr(script, "train_run", fake_train)
    args = ["--config", str(_write(tmp_path / "e.yaml", _definition())),
            "--out", str(tmp_path / "runs")]

    assert script.main([*args, "--dry-run"]) == 0
    assert calls == [] and "do treningu 4" in capsys.readouterr().out

    assert script.main(args) == 1
    assert len(calls) == 4 and "Nieudane: b s1" in capsys.readouterr().out

    broken.clear()
    calls.clear()
    assert script.main(args) == 0
    assert calls == [("b", 1)]


def test_script_adds_missing_evaluations_without_training(tmp_path, script, monkeypatch):
    own = "data/splits/own_crops_v2.json"
    definition = _definition(seeds=[1], variants=[{"name": "a"}],
                             evaluate=["val", {"split": "test", "split_file": own}])
    config = expand_config(plan_runs(definition)[0].config)
    run_dir = _finish(start_run("e01", "a", 1, config, root=tmp_path / "runs"))
    # ocena na starszej wersji własnego zbioru nie może uchodzić za aktualną
    (run_dir / "metrics" / "eval_own_test.json").write_text(
        json.dumps({"split_file": "own_crops_v1.json"}))
    calls = []

    def fake_evaluate(path, split, device=None, split_file=None, plots=True):
        calls.append((path, split, split_file, plots))
        name = "own_test" if split_file else split
        result = {"split": name, "accuracy": 0.5}
        if split_file:
            result["split_file"] = Path(split_file).name
        (path / "metrics" / f"eval_{name}.json").write_text(json.dumps(result))
        return result

    monkeypatch.setattr(script, "evaluate_run", fake_evaluate)
    monkeypatch.setattr(script, "train_run", lambda *a, **k: pytest.fail("zbędny trening"))
    args = ["--config", str(_write(tmp_path / "e.yaml", definition)), "--out", str(tmp_path / "runs")]
    assert script.main(args) == 0
    assert calls == [(run_dir, "val", None, False), (run_dir, "test", own, False)]
    calls.clear()
    assert script.main(args) == 0 and calls == []


@pytest.mark.parametrize("path", sorted((REPO_ROOT / "configs" / "experiments").glob("e[0-9]*.yaml")),
                         ids=lambda p: p.stem)
def test_repository_definitions_are_valid(path):
    for run in plan_runs(load_definition(path)):
        expand_config(run.config)
