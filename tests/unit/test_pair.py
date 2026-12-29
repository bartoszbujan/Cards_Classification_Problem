import copy
import json

import numpy as np
import pytest
import torch
import yaml

from cardvision.classification.base import TorchCardClassifier
from cardvision.classification.models import build_model, card_log_probs, count_parameters
from cardvision.classification.pair import build_pair_run
from cardvision.classification.train import expand_config
from cardvision.labels import NUM_RANKS
from cardvision.utils.experiment import start_run
from cardvision.utils.grid import find_completed, load_definition, plan_runs

DEFINITION = {
    "experiment": "e03", "base": "configs/classifier/simple_cnn.yaml", "seeds": [1],
    "variants": [
        {"name": "r", "set": {"model.num_classes": 13, "input.target": "rank"}},
        {"name": "s", "set": {"model.num_classes": 4, "input.target": "suit"}},
        {"name": "p", "pair": {"rank": "r", "suit": "s"}}]}


@pytest.fixture
def parts(tmp_path):
    torch.manual_seed(0)
    out = {}
    for run, name, seconds in zip(plan_runs(DEFINITION), ("rank", "suit"), (10.0, 5.5)):
        config = expand_config(run.config)
        d = start_run("e03", run.variant, 1, config, tmp_path)
        torch.save({"model": build_model(config["model"]).state_dict(), "config": config},
                   d / "weights" / "best.pt")
        (d / "metrics" / "summary.json").write_text(json.dumps({"train_time_s": seconds}))
        out[name] = d
    return out


def test_pair_combines_both_models(tmp_path, parts):
    run = plan_runs(DEFINITION)[2]
    run_dir, summary = build_pair_run(run.config, parts, "e03", "p", tmp_path)
    assert find_completed(expand_config(run.config), ["e03"], tmp_path) == run_dir
    assert summary["train_time_s"] == 15.5

    models = {}
    for name, d in parts.items():
        state = torch.load(d / "weights" / "best.pt")
        models[name] = build_model(state["config"]["model"]).eval()
        models[name].load_state_dict(state["model"])
    assert summary["parameters"] == sum(count_parameters(m) for m in models.values())

    pair = TorchCardClassifier(run_dir / "weights" / "best.pt", "cpu")
    images = list(np.random.default_rng(0).integers(0, 256, (3, 224, 160, 3), np.uint8))
    probs = pair.predict(images)
    with torch.no_grad():
        rank, suit = (models[n](pair.to_tensor(images)) for n in ("rank", "suit"))
    assert np.allclose(probs, card_log_probs(rank, suit).exp().numpy(), atol=1e-5)
    # karta to złożenie najlepszej figury i najlepszego koloru
    assert (probs.argmax(1) == (suit.argmax(1) * NUM_RANKS + rank.argmax(1)).numpy()).all()


def test_swapped_parts_are_rejected(tmp_path, parts):
    swapped = {"rank": parts["suit"], "suit": parts["rank"]}
    config = plan_runs(DEFINITION)[2].config
    config["model"]["rank"], config["model"]["suit"] = config["model"]["suit"], config["model"]["rank"]
    with pytest.raises(ValueError, match="oczekiwany 'rank'"):
        build_pair_run(config, swapped, "e03", "p", tmp_path)


def test_plan_marks_parts_and_pair():
    rank, suit, pair = plan_runs(DEFINITION)
    assert rank.part and suit.part and not pair.part and rank.pair is None
    assert pair.pair == {"rank": rank.config, "suit": suit.config}
    assert pair.config["input"]["target"] == "rank_suit"


@pytest.mark.parametrize("change", [
    {"pair": {"rank": "r"}}, {"pair": {"rank": "r", "suit": "x"}},
    {"pair": {"rank": "r", "suit": "s"}, "set": {"training.epochs": 1}}])
def test_invalid_pair(tmp_path, change):
    definition = copy.deepcopy(DEFINITION)
    definition["variants"][2] = {"name": "p", **change}
    path = tmp_path / "e.yaml"
    path.write_text(yaml.safe_dump(definition), encoding="utf-8")
    with pytest.raises(ValueError, match="Para"):
        load_definition(path)


def test_parts_must_share_protocol():
    definition = copy.deepcopy(DEFINITION)
    definition["variants"][1]["set"]["training.batch_size"] = 8
    with pytest.raises(ValueError, match="protokół"):
        plan_runs(definition)
