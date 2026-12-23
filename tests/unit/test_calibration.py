import json
import sys

import numpy as np
import pytest
import torch

from cardvision.classification.calibration import (
    apply_temperature,
    calibration_report,
    expected_calibration_error,
    fit_temperature,
    plot_reliability,
    reliability_bins,
)
from cardvision.classification.train import train_run
from cardvision.utils.experiment import REPO_ROOT

from test_train import _run_cfg, _write_split

sys.path.insert(0, str(REPO_ROOT / "scripts"))

import calibrate  # noqa: E402


def _ece(confidence, correct, n_bins=10):
    return expected_calibration_error(reliability_bins(confidence, correct, n_bins))


def test_ece_zero_for_perfect_calibration():
    # pewność 0,75 i trafione 3 z 4; pewność 1 i wszystkie trafione
    assert _ece([0.75] * 4 + [1.0] * 4, [1, 1, 1, 0, 1, 1, 1, 1]) == pytest.approx(0)


def test_ece_weighted_by_bin_size():
    # 3 próbki z różnicą 0,1 i jedna z różnicą 0,55
    assert _ece([0.9, 0.9, 0.9, 0.55], [1, 1, 1, 0]) == pytest.approx((3 * 0.1 + 0.55) / 4)


def test_bin_edges_and_empty_bins():
    bins = reliability_bins([0.0, 0.5, 0.51, 1.0, 1 + 1e-7], [0, 1, 1, 1, 1], n_bins=4)
    assert [b.count for b in bins] == [1, 1, 1, 2]
    empty = reliability_bins([0.9], [1], n_bins=2)[0]
    assert (empty.count, empty.confidence, empty.accuracy) == (0, None, None)


@pytest.mark.parametrize("confidence, correct, n_bins", [
    ([], [], 10), ([0.5], [1, 0], 10), ([1.2], [1], 10), ([np.nan], [1], 10), ([0.5], [1], 0)])
def test_invalid_input_rejected(confidence, correct, n_bins):
    with pytest.raises(ValueError):
        reliability_bins(confidence, correct, n_bins)


def test_report_and_plot(tmp_path):
    probs = np.array([[0.7, 0.2, 0.1], [0.3, 0.6, 0.1]])
    report = calibration_report(np.log(probs), [0, 0])
    assert report["accuracy"] == 0.5
    assert report["mean_confidence"] == pytest.approx(0.65)
    assert report["ece"] == pytest.approx((0.3 + 0.6) / 2)
    assert report["nll"] == pytest.approx(-(np.log(0.7) + np.log(0.3)) / 2)
    assert plot_reliability({"przed": report, "po": report}, tmp_path / "plots" / "r.png").stat().st_size > 0


def _calibrated_sample(n=20000):
    """Log-prawdopodobieństwa i etykiety wylosowane dokładnie z tych rozkładów."""
    rng = np.random.default_rng(0)
    log_probs = apply_temperature(rng.normal(0, 2, (n, 5)), 1.0)
    return log_probs, (rng.random((n, 1)) > np.exp(log_probs).cumsum(1)).sum(1).clip(max=4)


@pytest.mark.parametrize("temperature", [0.3, 1.0, 3.0])
def test_temperature_keeps_class_order(temperature):
    log_probs = _calibrated_sample(200)[0]
    scaled = apply_temperature(log_probs, temperature)
    np.testing.assert_allclose(np.exp(scaled).sum(1), 1)
    assert (np.argsort(scaled, 1) == np.argsort(log_probs, 1)).all()
    if temperature == 1.0:
        np.testing.assert_allclose(scaled, log_probs, atol=1e-12)


@pytest.mark.parametrize("distortion", [0.5, 1.0, 2.0])
def test_fit_recovers_known_temperature(distortion):
    log_probs, y_true = _calibrated_sample()
    distorted = apply_temperature(log_probs, 1 / distortion)
    fitted = fit_temperature(distorted, y_true)
    assert fitted == pytest.approx(distortion, rel=0.05)
    report = calibration_report(apply_temperature(distorted, fitted), y_true)
    assert report["ece"] < 0.02


def test_fit_rejects_data_without_minimum():
    with pytest.raises(ValueError, match="minimum"):
        fit_temperature(np.log([[0.6, 0.4], [0.3, 0.7]]), [0, 1])


@pytest.mark.parametrize("temperature", [0, -1, np.nan, np.inf])
def test_invalid_temperature_rejected(temperature):
    with pytest.raises(ValueError):
        apply_temperature(np.log([[0.6, 0.4]]), temperature)


def test_script_writes_outputs_and_rejects_test_split(tmp_path, monkeypatch):
    run_dir, summary = train_run(_run_cfg(_write_split(tmp_path)), "test", "cal",
                                 root=tmp_path / "exp", device=torch.device("cpu"))
    config = tmp_path / "calibration.yaml"
    config.write_text("split: val\nn_bins: 5\n", encoding="utf-8")
    # cztery obrazy jednej karty nie wystarczą do dopasowania
    monkeypatch.setattr(calibrate, "fit_temperature", lambda *_: 0.5)
    args = ["--run", str(run_dir), "--config", str(config), "--device", "cpu"]
    assert calibrate.main(args) == 0
    saved = json.loads((run_dir / "metrics" / "calibration_val.json").read_text(encoding="utf-8"))
    assert saved["raw"]["accuracy"] == pytest.approx(summary["val_acc"])
    assert saved["temperature"] == 0.5
    assert saved["calibrated"]["accuracy"] == saved["raw"]["accuracy"]
    assert len(saved["raw"]["bins"]) == 5
    assert (run_dir / "plots" / "reliability_val.png").is_file()

    config.write_text("split: test\nn_bins: 5\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        calibrate.main(args)
