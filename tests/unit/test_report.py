import importlib.util
import json
import math
from pathlib import Path

import pandas as pd
import pytest
import yaml

from cardvision.classification.train import expand_config
from cardvision.evaluation import plots
from cardvision.evaluation.report import (
    aggregate,
    collect,
    convergence_epoch,
    draw,
    format_cell,
    metric_info,
    report_section,
)
from cardvision.utils.experiment import start_run
from cardvision.utils.grid import load_definition, plan_runs

REPO_ROOT = Path(__file__).resolve().parents[2]
KEYS = ["val.accuracy", "time.cuda", "parameters"]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _definition(**changes):
    return {
        "experiment": "e01", "base": "configs/classifier/resnet18.yaml", "seeds": [1, 2, 3],
        "evaluate": ["val"],
        "variants": [{"name": "b", "label": "Model B"},
                     {"name": "a", "set": {"input.size": [91, 128]}}],
        "report": {"metrics": KEYS, "plots": [
            {"type": "scatter", "name": "punkty", "x": "time.cuda", "y": "val.accuracy"},
            {"type": "curves", "name": "krzywe"},
            {"type": "bars", "name": "slupki", "metrics": ["val.accuracy"]},
            {"type": "dual_axis", "name": "osie", "x": "input_height", "left": "val.accuracy",
             "right": "time.cuda"}]},
        **changes}


def _write_runs(root, definition):
    """Przebiegi z ręcznie zapisanymi wynikami: wariant b ma 0,90 / 0,92 / 0,94."""
    dirs = {}
    for run in plan_runs(definition):
        d = start_run("e01", run.variant, run.seed, expand_config(run.config), root)
        accuracy = {"b": 0.88, "a": 0.70}[run.variant] + 0.02 * run.seed
        metrics = d / "metrics"
        (metrics / "summary.json").write_text(json.dumps(
            {"parameters": 11_000_000, "train_time_s": 300, "best_epoch": 2, "epochs_run": 2}))
        (metrics / "eval_val.json").write_text(json.dumps({"accuracy": accuracy, "n": 10}))
        pd.DataFrame({"epoch": [1, 2], "val_loss": [2.0, 1.0],
                      "val_acc": [0.5, accuracy]}).to_csv(metrics / "training_log.csv", index=False)
        if run.seed == 1:
            (metrics / "inference_time.json").write_text(json.dumps(
                {"cuda": {"median_ms": 2.5, "peak_memory_mb": 60.0}}))
        dirs[run.variant, run.seed] = d
    return dirs


def test_aggregate_known_values(tmp_path):
    definition = _definition()
    _write_runs(tmp_path, definition)
    collected = collect(definition, KEYS, tmp_path)
    assert collected.missing == [] and len(collected.runs) == 6
    table = aggregate(collected.runs, KEYS)
    assert list(table["variant"]) == ["b", "a"]   # kolejność z definicji, nie alfabetyczna
    b = table.iloc[0]
    assert b["val.accuracy.mean"] == pytest.approx(0.92)
    assert b["val.accuracy.std"] == pytest.approx(0.02)   # dzielnik n - 1; dla n byłoby 0,0163
    assert (b["time.cuda.mean"], b["time.cuda.n"]) == (2.5, 1) and math.isnan(b["time.cuda.std"])


def test_format_cell():
    assert format_cell(0.92, 0.0204, metric_info("val.accuracy")) == "92,0 ± 2,0"
    assert format_cell(11.2e6, 0.0, metric_info("parameters")) == "11,20"
    assert format_cell(float("nan"), float("nan"), metric_info("time.cpu")) == "—"


def test_convergence_epoch_is_first_within_one_point():
    log = pd.DataFrame({"epoch": [1, 2, 3, 4, 5], "val_acc": [0.5, 0.889, 0.895, 0.88, 0.9]})
    assert convergence_epoch(log) == 3   # 0,889 to 1,1 pp poniżej maksimum


def test_curves_limited_to_selected_variants(tmp_path, monkeypatch):
    definition = _definition()
    _write_runs(tmp_path, definition)
    collected = collect(definition, KEYS, tmp_path)
    drawn = []
    monkeypatch.setattr(plots, "curves", lambda series, *_: drawn.append([s["label"] for s in series]))
    table = aggregate(collected.runs, KEYS)
    for variants in ({"variants": ["b"]}, {}):
        draw({"type": "curves", "name": "k", **variants}, table, collected.logs, tmp_path / "k")
    assert drawn == [["Model B"], ["Model B", "a"]]


def test_product_and_confusion_from_saved_results(tmp_path):
    definition = _definition()
    definition["report"] = {"metrics": ["val.accuracy", "val.rank_suit_product"], "plots": [
        {"type": "confusion", "name": "kolor", "split": "val", "of": "suit", "variants": ["b"]}]}
    for d in _write_runs(tmp_path, definition).values():
        (d / "metrics" / "eval_val.json").write_text(json.dumps(
            {"accuracy": 0.75, "rank_accuracy": 0.8, "suit_accuracy": 0.9}))
        pd.DataFrame({"true": ["AS", "AH"], "pred": ["AS", "AD"]}).to_csv(
            d / "metrics" / "predictions_val.csv", index=False)
    collected = collect(definition, ["val.accuracy", "val.rank_suit_product"], tmp_path)
    assert collected.missing == []
    assert collected.runs["val.rank_suit_product"].tolist() == pytest.approx([0.72] * 6)
    drawn = []
    with pytest.MonkeyPatch.context() as m:
        m.setattr(plots, "confusion", lambda panels, labels, path: drawn.append((panels, labels)))
        draw(definition["report"]["plots"][0], aggregate(collected.runs, []), collected.logs,
             tmp_path / "k", collected.predictions)
    [([panel], labels)] = drawn
    assert panel["label"] == "Model B" and panel["cm"].sum() == 6   # 2 obrazy x 3 ziarna
    hearts, diamonds = labels.index("♥"), labels.index("♦")
    assert panel["cm"][hearts, diamonds] == 3


def test_times_come_from_experiment_measurement(tmp_path):
    definition = _definition()
    dirs = _write_runs(tmp_path, definition)
    (tmp_path / "e01").mkdir()
    (tmp_path / "e01" / "inference_time.json").write_text(json.dumps(
        {v: {"run": dirs[v, 1].name, "cuda": {"median_ms": 9.0}} for v in "ab"}))
    runs = collect(definition, KEYS, tmp_path).runs
    assert runs["time.cuda"].dropna().tolist() == [9.0, 9.0]   # nie 2,5 z katalogów przebiegów


def test_time_of_reused_run_is_not_taken_from_other_experiment(tmp_path):
    _write_runs(tmp_path, _definition())
    missing = collect(_definition(experiment="e02", reuse=["e01"]), KEYS, tmp_path).missing
    assert missing == ["b: brak pomiaru time.cuda", "a: brak pomiaru time.cuda"]


def test_collect_reports_missing(tmp_path):
    definition = _definition()
    dirs = _write_runs(tmp_path, definition)
    (dirs["a", 2] / "metrics" / "eval_val.json").unlink()
    (dirs["b", 3] / "metrics" / "summary.json").unlink()
    (dirs["a", 1] / "metrics" / "inference_time.json").unlink()
    assert sorted(collect(definition, KEYS, tmp_path).missing) == [
        "a s2: brak val.accuracy", "a: brak pomiaru time.cuda",
        "b s3: brak ukończonego przebiegu"]


def test_script_writes_report_with_sources(tmp_path):
    script = _load_script("make_report")
    definition = _definition()
    dirs = _write_runs(tmp_path / "runs", definition)
    config = tmp_path / "e.yaml"
    config.write_text(yaml.safe_dump(definition), encoding="utf-8")
    args = ["--config", str(config), "--root", str(tmp_path / "runs")]

    assert script.main(args) == 0
    out = tmp_path / "runs" / "e01"
    assert "| Model B | 3 | 92,0 ± 2,0 | 2,50 | 11,00" in (
        out / "tables" / "wyniki.md").read_text(encoding="utf-8")
    saved = pd.read_csv(out / "tables" / "wyniki.csv")
    assert saved["val.accuracy.mean"].tolist() == pytest.approx([0.92, 0.74])
    for name in ("punkty", "krzywe", "slupki", "osie"):
        for ext in ("pdf", "png", "sources.json"):
            assert (out / "plots" / f"{name}.{ext}").stat().st_size > 0
    sources = json.loads((out / "plots" / "punkty.sources.json").read_text(encoding="utf-8"))
    assert {r["run"] for r in sources["runs"]} == {d.name for d in dirs.values()}
    assert all(r["commit"] for r in sources["runs"]) and sources["partial"] is False


def test_script_refuses_incomplete_report(tmp_path, capsys):
    script = _load_script("make_report")
    definition = _definition()
    dirs = _write_runs(tmp_path / "runs", definition)
    (dirs["a", 2] / "metrics" / "eval_val.json").unlink()
    config = tmp_path / "e.yaml"
    config.write_text(yaml.safe_dump(definition), encoding="utf-8")
    args = ["--config", str(config), "--root", str(tmp_path / "runs")]
    out = tmp_path / "runs" / "e01"

    assert script.main(args) == 1
    assert not out.exists() and "a s2: brak val.accuracy" in capsys.readouterr().out
    assert script.main([*args, "--partial"]) == 0
    assert "Raport częściowy" in (out / "tables" / "wyniki_czesciowy.md").read_text(encoding="utf-8")
    assert not (out / "tables" / "wyniki.md").exists()


def test_metric_limited_to_selected_seeds(tmp_path):
    script = _load_script("make_report")
    definition = _definition()
    definition["report"]["metrics"] = ["val.accuracy", "train_time_s"]
    definition["report"]["only_seeds"] = {"train_time_s": {"seeds": [2, 3], "reason": "obciążenie"}}
    dirs = _write_runs(tmp_path / "runs", definition)
    path = dirs["b", 1] / "metrics" / "summary.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"train_time_s": 900}))
    config = tmp_path / "e.yaml"
    config.write_text(yaml.safe_dump(definition), encoding="utf-8")
    assert script.main(["--config", str(config), "--root", str(tmp_path / "runs")]) == 0
    text = (tmp_path / "runs" / "e01" / "tables" / "wyniki.md").read_text(encoding="utf-8")
    assert "| Model B | 3 | 92,0 ± 2,0 | 300 ± 0 |" in text   # dokładność dalej z trzech ziaren
    assert "tylko ziarna 2, 3 - obciążenie." in text


@pytest.mark.parametrize("report, message", [
    ({"metrics": []}, "report.metrics"),
    ({"metrics": ["val.acuracy"]}, "Nieznana metryka"),
    ({"metrics": ["test.accuracy"]}, "evaluate"),
    ({"metrics": KEYS, "plots": [{"type": "pie", "name": "x"}]}, "Nieznany typ"),
    ({"metrics": KEYS, "plots": [{"type": "scatter", "name": "x", "x": "time.cuda"}]}, "wymagane pola"),
    ({"metrics": KEYS, "plots": [{"type": "bars", "name": "x", "metrics": ["val.accuracy", "val.macro_f1"]}]},
     "wspólną skalę"),
    ({"metrics": KEYS, "plots": [{"type": "curves", "name": "x", "variants": ["c"]}]},
     "nieznane warianty"),
    ({"metrics": KEYS, "plots": [{"type": "confusion", "name": "x", "split": "val", "of": "card"}]},
     "rank albo suit"),
    ({"metrics": KEYS, "only_seeds": {"parameters": {"seeds": [9], "reason": "x"}}}, "spoza"),
])
def test_invalid_report_section(report, message):
    with pytest.raises(ValueError, match=message):
        report_section(_definition(report=report))


def test_saved_pdf_is_reproducible(tmp_path):
    points = [{"label": "a", "x": 1.0, "y": 2.0, "x_std": float("nan"), "y_std": 0.1}]
    first, _ = plots.scatter(points, "x", "y", tmp_path / "a")
    second, _ = plots.scatter(points, "x", "y", tmp_path / "b")
    assert first.read_bytes() == second.read_bytes()


def test_benchmark_measures_every_variant(tmp_path):
    script = _load_script("benchmark_classifier")

    class Fake:
        calls = 0

        def predict(self, images):
            self.calls += 1

    models = {"a": Fake(), "b": Fake()}
    times = script.measure(models, [None, None], repeats=3, warmup=4)
    assert {k: len(v) for k, v in times.items()} == {"a": 6, "b": 6}
    assert models["a"].calls == 4 + 3 * 3


@pytest.mark.parametrize("path", sorted((REPO_ROOT / "configs" / "experiments").glob("e[0-9]*.yaml")),
                         ids=lambda p: p.stem)
def test_repository_report_sections_are_valid(path):
    report_section(load_definition(path))
