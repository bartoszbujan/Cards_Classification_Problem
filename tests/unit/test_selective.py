import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest

from cardvision.classification.selective import (
    area_under_risk_coverage,
    choose_threshold,
    confidence_score,
    plot_risk_coverage,
    risk_coverage_curve,
    threshold_stats,
)
from cardvision.utils.experiment import REPO_ROOT


@pytest.fixture(scope="module")
def script():
    path = REPO_ROOT / "scripts" / "select_threshold.py"
    spec = importlib.util.spec_from_file_location("select_threshold", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(threshold, accuracy, coverage=0.5):
    return {"threshold": threshold, "selective_accuracy": accuracy, "coverage": coverage}


def test_confidence_measures():
    probs = np.array([[0.1, 0.6, 0.3], [0.5, 0.5, 0.0]])
    np.testing.assert_allclose(confidence_score(probs, "max"), [0.6, 0.5])
    np.testing.assert_allclose(confidence_score(probs, "margin"), [0.3, 0.0])
    with pytest.raises(ValueError, match="miara"):
        confidence_score(probs, "entropia")


def test_risk_coverage_curve():
    coverage, risk = risk_coverage_curve([0.6, 0.9, 0.8, 0.7], [0, 1, 1, 0])
    np.testing.assert_allclose(coverage, [0.25, 0.5, 0.75, 1])
    np.testing.assert_allclose(risk, [0, 0, 1 / 3, 1 / 2])


def test_equal_scores_accepted_together():
    # kolejność próbek o tej samej pewności nie może wpływać na wynik
    for correct in ([1, 1, 0], [1, 0, 1]):
        coverage, risk = risk_coverage_curve([0.9, 0.5, 0.5], correct)
        np.testing.assert_allclose(coverage, [1 / 3, 1])
        np.testing.assert_allclose(risk, [0, 1 / 3])


def test_aurc_rewards_errors_with_low_confidence():
    good = area_under_risk_coverage([0.9, 0.8, 0.1], [1, 1, 0])
    bad = area_under_risk_coverage([0.9, 0.8, 0.1], [0, 1, 1])
    assert good == pytest.approx(1 / 9) and bad > good


def test_threshold_stats():
    stats = threshold_stats([0.9, 0.8, 0.8, 0.3], [1, 0, 1, 1], 0.8)
    assert (stats["accepted"], stats["accepted_errors"], stats["rejected_correct"]) == (3, 1, 1)
    assert stats["coverage"] == 0.75
    assert stats["selective_accuracy"] == pytest.approx(2 / 3)
    assert threshold_stats([0.5], [1], 0.9)["selective_accuracy"] is None


def test_choose_threshold_ignores_accidental_peak():
    table = [_row(0.5, 0.95), _row(0.6, 0.995), _row(0.7, 0.98), _row(0.8, 0.99), _row(0.9, 1.0),
             _row(0.95, None)]
    assert choose_threshold(table, 0.99)["threshold"] == 0.8
    assert choose_threshold(table[:3], 0.99) is None


@pytest.mark.parametrize("maximum, margin, expected", [
    (0.80, 0.805, "max"), (0.80, 0.82, "margin"), (0.80, None, "max"),
    (None, 0.5, "margin"), (None, None, None)])
def test_choose_measure(script, maximum, margin, expected):
    chosen = {name: None if c is None else {"coverage": c}
              for name, c in (("max", maximum), ("margin", margin))}
    assert script.choose_measure(chosen, 0.01) == expected


def test_verify_runs_once(script, tmp_path):
    (tmp_path / "metrics").mkdir()
    (tmp_path / "metrics" / "threshold_verify.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="już sprawdzony"):
        script.verify(tmp_path, {}, SimpleNamespace(), None)


def test_plot(tmp_path):
    scores, correct = [0.9, 0.8, 0.1], [1, 1, 0]
    chosen = {"max": threshold_stats(scores, correct, 0.5), "margin": None}
    curves = {m: risk_coverage_curve(scores, correct) for m in chosen}
    path = plot_risk_coverage(curves, chosen, 0.99, tmp_path / "rc.png")
    assert path.stat().st_size > 0
