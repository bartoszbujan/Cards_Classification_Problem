import json

import pandas as pd
import pytest
import torch

from cardvision.classification.evaluate import describe, evaluate_run
from cardvision.classification.train import train_run

# pytest dodaje katalog testów do ścieżki importu, więc pomocnicze funkcje są wspólne
from test_train import _run_cfg, _write_split

CPU = torch.device("cpu")


def test_evaluate_run_writes_outputs(tmp_path):
    run_dir, summary = train_run(_run_cfg(_write_split(tmp_path)), "test", "eval",
                                 root=tmp_path / "exp", device=CPU)
    result = evaluate_run(run_dir, "val", CPU)

    # ewaluacja musi dać tę samą dokładność co walidacja w pętli treningowej
    assert result["accuracy"] == pytest.approx(summary["val_acc"])
    assert result["n"] == 4 and result["split"] == "val"
    saved = json.loads((run_dir / "metrics" / "eval_val.json").read_text(encoding="utf-8"))
    assert saved == result

    preds = pd.read_csv(run_dir / "metrics" / "predictions_val.csv")
    assert len(preds) == 4 and set(preds["true"]) == {"AS"}
    assert preds["confidence"].between(0, 1).all()
    assert len(pd.read_csv(run_dir / "metrics" / "per_class_val.csv")) == 52
    for name in ["confusion_cards_val.png", "confusion_ranks_val.png", "confusion_suits_val.png"]:
        assert (run_dir / "plots" / name).is_file()
    assert "accuracy" in describe(result)


def test_other_split_file_does_not_overwrite_results(tmp_path):
    split_file = _write_split(tmp_path)
    run_dir, _ = train_run(_run_cfg(split_file), "test", "own", root=tmp_path / "exp", device=CPU)
    evaluate_run(run_dir, "val", CPU)
    before = (run_dir / "metrics" / "eval_val.json").read_bytes()
    data = json.loads(split_file.read_text(encoding="utf-8"))
    own = tmp_path / "own_crops_v1.json"
    own.write_text(json.dumps(data | {"splits": {"val": data["splits"]["val"][:3]}}),
                   encoding="utf-8")
    result = evaluate_run(run_dir, "val", CPU, split_file=own)
    assert (result["split"], result["n"]) == ("own_val", 3)
    assert (run_dir / "metrics" / "predictions_own_val.csv").is_file()
    assert (run_dir / "metrics" / "eval_val.json").read_bytes() == before


def test_evaluate_without_plots(tmp_path):
    run_dir, _ = train_run(_run_cfg(_write_split(tmp_path)), "test", "np",
                           root=tmp_path / "exp", device=CPU)
    evaluate_run(run_dir, "val", CPU, plots=False)
    assert (run_dir / "metrics" / "predictions_val.csv").is_file()
    assert list((run_dir / "plots").iterdir()) == []


def test_evaluate_multihead_run(tmp_path):
    cfg = _run_cfg(_write_split(tmp_path))
    cfg["model"]["multihead"] = True
    cfg["input"]["target"] = "rank_suit"
    run_dir, summary = train_run(cfg, "test", "mh", root=tmp_path / "exp", device=CPU)
    result = evaluate_run(run_dir, "val", CPU)
    assert result["accuracy"] == pytest.approx(summary["val_acc"])
