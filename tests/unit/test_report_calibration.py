import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from cardvision.classification.calibration import calibration_report
from cardvision.evaluation import plots
from cardvision.utils.experiment import REPO_ROOT


@pytest.fixture(scope="module")
def script():
    scripts = REPO_ROOT / "scripts"
    with pytest.MonkeyPatch.context() as mp:
        mp.syspath_prepend(str(scripts))
        spec = importlib.util.spec_from_file_location("report_calibration", scripts / "report_calibration.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


@pytest.fixture
def scores() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 5, 400)
    logits = rng.normal(0, 1, (400, 5))
    logits[np.arange(400), labels] += 4
    return logits - np.log(np.exp(logits).sum(1, keepdims=True)), labels


def test_threshold_never_below_grid_start(script, scores):
    log_probs, labels = scores
    rules = {"thresholds": {"start": 0.5, "stop": 0.99, "step": 0.01}, "target_accuracy": 0.5,
             "min_coverage_gain": 0.01}
    result = script.analyse(log_probs, labels, rules)
    assert [result["chosen"][m]["threshold"] for m in ("max", "margin")] == [0.5, 0.5]
    assert result["raw"]["accuracy"] == result["calibrated"]["accuracy"]


def test_scenario_content_matches_earlier_results(script):
    for photo in json.loads(script.BASELINE.read_text(encoding="utf-8")):
        cards = photo["cards"]
        truth = script.CONTENT[photo["source"]]
        assert len(cards) == len(truth)
        assert all(c["card"] == t for c, t in zip(cards, truth) if c["status"] == "pewna")


def test_scenario_table_separates_cards_and_other_objects(script):
    rows = [("AS", "AS", 0.99, True), ("KH", "KD", 0.95, True), ("2C", "3C", 0.4, False),
            (None, "5C", 0.93, True), (None, "5C", 0.2, False)]
    table = script.scenario_table(pd.DataFrame(
        [{"model": "current", "true": t, "pred": p, "score": s, "certain": c} for t, p, s, c in rows]))
    row = table.iloc[0]
    assert (row["cards"], row["certain_correct"], row["certain_wrong"], row["uncertain"]) == (3, 1, 1, 1)
    assert (row["other"], row["other_certain"], row["other_max_score"]) == (2, 1, 0.93)


def test_calibration_plots_are_saved(tmp_path, scores):
    report = calibration_report(*scores)
    files = plots.reliability([{"label": "przed", "bins": report["bins"], "ece": report["ece"]}], tmp_path / "a")
    curve = {"label": "maksimum", "coverage": [50, 100], "risk": [0, 2], "point": None}
    files += plots.risk_coverage([{"label": "x", "curves": [curve, {**curve, "point": (50, 0, 0.9, True)}]}],
                                 1.0, tmp_path / "b")
    assert len(files) == 4 and all(f.stat().st_size > 0 for f in files)
