import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

from cardvision.classification.models import RankSuitLoss, SimpleCNN, build_model
from cardvision.classification.train import (
    expand_config,
    fit,
    make_loaders,
    make_loss,
    make_optimizer,
    make_scheduler,
    train_run,
    training_config,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CPU = torch.device("cpu")
H, W = 48, 32   # małe obrazy, żeby testy na CPU trwały sekundy


def _cfg(target="card", **training):
    base = {"epochs": 3, "batch_size": 10, "num_workers": 0, "amp": False,
            "label_smoothing": 0.0, "optimizer": {"name": "adamw", "lr": 3e-3},
            "early_stopping": {"patience": 100}}
    base.update(training)
    return {"input": {"target": target}, "training": base}


def _loaders(n=10, target="card", seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 3, H, W, generator=g)
    if target == "rank_suit":
        ranks, suits = torch.arange(n) % 13, torch.arange(n) % 4
        ds = TensorDataset(x, ranks, suits)
        collate = lambda b: (torch.stack([i[0] for i in b]),   # noqa: E731
                             (torch.stack([i[1] for i in b]), torch.stack([i[2] for i in b])))
        loader = DataLoader(ds, batch_size=n, collate_fn=collate)
    else:
        loader = DataLoader(TensorDataset(x, torch.arange(n)), batch_size=n)
    return loader, loader


def _log(run_dir: Path) -> list[dict]:
    with open(run_dir / "metrics" / "training_log.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_training_config_defaults_and_errors():
    cfg = training_config({"training": {"epochs": 5, "optimizer": {"lr": 0.01}}})
    assert cfg["epochs"] == 5 and cfg["batch_size"] == 64
    assert cfg["optimizer"] == {"name": "adamw", "lr": 0.01, "weight_decay": 1e-4}
    with pytest.raises(ValueError, match="epoch"):
        training_config({"training": {"epoch": 5}})
    with pytest.raises(ValueError, match="monitor"):
        training_config({"training": {"early_stopping": {"monitor": "train_loss"}}})


def test_make_optimizer_and_scheduler():
    model = SimpleCNN(channels=(4, 8))
    model.freeze_backbone()
    opt = make_optimizer(model.parameters(), {"name": "adamw", "lr": 0.1, "weight_decay": 0.0})
    # tylko parametry głowy - zamrożone nie trafiają do optymalizatora
    assert sum(p.numel() for g in opt.param_groups for p in g["params"]) == 8 * 52 + 52
    assert make_optimizer(model.parameters(), {"name": "sgd", "lr": 0.1}, lr=0.5) \
        .param_groups[0]["lr"] == 0.5
    with pytest.raises(ValueError):
        make_optimizer(model.parameters(), {"name": "adam", "lr": 0.1})

    sched = make_scheduler(opt, {"name": "cosine"}, epochs=4)
    lrs = []
    for _ in range(4):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(0.1) and lrs == sorted(lrs, reverse=True)
    assert make_scheduler(opt, {"name": "none"}, 4) is None
    with pytest.raises(ValueError):
        make_scheduler(opt, {"name": "step"}, 4)


def test_make_loss():
    assert isinstance(make_loss(_cfg()), torch.nn.CrossEntropyLoss)
    loss = make_loss({**_cfg("rank_suit"), "loss": {"rank_weight": 2.0, "suit_weight": 0.5}})
    assert isinstance(loss, RankSuitLoss) and loss.rank_weight == 2.0
    with pytest.raises(ValueError, match="loss"):
        make_loss({**_cfg(), "loss": {"rank_weight": 2.0}})


# jeden batch na epokę, więc 100 epok to 100 kroków; stały LR, żeby nie wygasał przed końcem
_OVERFIT = _cfg(epochs=100, optimizer={"name": "adamw", "lr": 1e-2}, scheduler={"name": "none"})


def test_overfit_ten_images(tmp_path):
    # kod uczący musi umieć zapamiętać 10 przykładów - inaczej błąd jest w pętli, nie w danych
    torch.manual_seed(0)
    model = SimpleCNN(num_classes=10, channels=(16, 32), dropout=0.0)
    train, val = _loaders()
    summary = fit(model, train, val, _OVERFIT, tmp_path, CPU)
    assert summary["val_acc"] == 1.0
    assert summary["val_loss"] < 0.1
    assert (tmp_path / "weights" / "best.pt").is_file()
    assert json.loads((tmp_path / "metrics" / "summary.json").read_text(encoding="utf-8")) == summary
    rows = _log(tmp_path)
    assert len(rows) == 100 and float(rows[-1]["train_acc"]) == 1.0


def test_best_weights_restored(tmp_path):
    torch.manual_seed(0)
    model = SimpleCNN(num_classes=10, channels=(8,), dropout=0.0)
    train, val = _loaders()
    summary = fit(model, train, val, _cfg(epochs=5), tmp_path, CPU)
    saved = torch.load(tmp_path / "weights" / "best.pt")
    assert saved["epoch"] == summary["best_epoch"]
    assert all(torch.equal(saved["model"][k], v) for k, v in model.state_dict().items())


def test_warmup_freezes_then_unfreezes(tmp_path):
    torch.manual_seed(0)
    model = SimpleCNN(num_classes=10, channels=(8, 16), dropout=0.0)
    before = {k: v.clone() for k, v in model.features.state_dict().items()}
    train, val = _loaders()
    fit(model, train, val, _cfg(epochs=2, freeze_epochs=2, freeze_lr=0.01), tmp_path / "a", CPU)
    # cały trening w warm-upie: kręgosłup (wagi i statystyki BatchNorm) bez zmian
    assert all(torch.equal(before[k], v) for k, v in model.features.state_dict().items())
    assert not model.backbone_frozen and all(p.requires_grad for p in model.parameters())

    fit(model, train, val, _cfg(epochs=4, freeze_epochs=2, freeze_lr=0.01), tmp_path / "b", CPU)
    rows = _log(tmp_path / "b")
    assert [r["frozen"] for r in rows] == ["1", "1", "0", "0"]
    assert float(rows[0]["lr"]) == 0.01 and float(rows[2]["lr"]) == 3e-3


def test_frozen_model_ignores_warmup(tmp_path):
    model = SimpleCNN(num_classes=10, channels=(8,), dropout=0.0)
    model.freeze_backbone()
    train, val = _loaders()
    fit(model, train, val, _cfg(epochs=3, freeze_epochs=1), tmp_path, CPU)
    assert [r["frozen"] for r in _log(tmp_path)] == ["1", "1", "1"]
    assert model.backbone_frozen


def test_early_stopping(tmp_path):
    # LR = 0: strata walidacyjna stała, więc poprawa jest tylko w pierwszej epoce
    model = SimpleCNN(num_classes=10, channels=(8,), dropout=0.0)
    train, val = _loaders()
    cfg = _cfg(epochs=20, optimizer={"name": "adamw", "lr": 0.0},
               early_stopping={"patience": 3})
    summary = fit(model, train, val, cfg, tmp_path, CPU)
    assert summary["stopped_early"] and summary["epochs_run"] == 4
    assert summary["best_epoch"] == 1


def test_rank_suit_training(tmp_path):
    torch.manual_seed(0)
    model = build_model({"name": "simple_cnn", "multihead": True, "channels": [16, 32],
                         "dropout": 0.0})
    train, val = _loaders(target="rank_suit")
    summary = fit(model, train, val, {**_OVERFIT, "input": {"target": "rank_suit"}}, tmp_path, CPU)
    assert summary["val_acc"] == summary["val_rank_acc"] == summary["val_suit_acc"] == 1.0
    assert {"val_loss_rank", "val_loss_suit"} <= set(_log(tmp_path)[0])


def _write_split(tmp_path: Path, n: int = 4) -> Path:
    # n kopii tego samego obrazu - różnice na wyjściu pochodzą wyłącznie z augmentacji
    image = np.random.default_rng(0).integers(0, 256, (224, 224, 3), dtype=np.uint8)
    entries = []
    for i in range(n):
        rel = f"train/AS/{i}.png"
        path = tmp_path / "img" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".png", image)[1].tofile(path)
        entries.append({"file": rel, "label": "AS", "group": i})
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"root": str(tmp_path / "img"),
                                 "splits": {"train": entries, "val": entries}}), encoding="utf-8")
    return split


def _data_cfg(split: Path, aug: str, workers: int) -> dict:
    return {"data": {"split_file": str(split), "augmentation": f"configs/augmentation/{aug}.yaml"},
            "input": {"size": [160, 224]},
            "training": {"batch_size": 1, "num_workers": workers}}


def test_make_loaders(tmp_path):
    train, val = make_loaders(_data_cfg(_write_split(tmp_path), "none", 0))
    x, y = next(iter(train))
    assert x.shape == (1, 3, 224, 160) and y.tolist() == [51]
    assert val.dataset.transform is None and train.dataset.transform is not None


def test_workers_get_different_augmentation_seeds(tmp_path):
    # bez osobnego ziarna albumentations każdy worker losowałby te same transformacje
    cfg = _data_cfg(_write_split(tmp_path), "full", 2)
    train, _ = make_loaders(cfg)
    train = DataLoader(train.dataset, batch_size=1, shuffle=False, num_workers=2,
                       worker_init_fn=train.worker_init_fn)
    xs = [x for x, _ in train]
    assert not torch.equal(xs[0], xs[1])   # pierwsze obrazy z dwóch różnych workerów


def test_val_augmentation_is_the_same_in_every_epoch(tmp_path):
    cfg = _data_cfg(_write_split(tmp_path), "full", 0)
    assert "val_augmentation" not in expand_config(cfg)["data"]
    cfg["data"]["val_augmentation"] = "configs/augmentation/full.yaml"
    assert expand_config(cfg)["data"]["val_augmentation"]["name"] == "full"
    first, second = make_loaders(cfg)[1], make_loaders({**cfg, "training": {
        **cfg["training"], "seed": 7}})[1]
    xs = [x for x, _ in first]
    assert not torch.equal(xs[0], xs[1])   # te same obrazy, różne ziarna
    for again in (first, second):
        assert all(torch.equal(x, y) for x, (y, _) in zip(xs, again, strict=True))


def test_expand_config_inlines_augmentation(tmp_path):
    cfg = {"data": {"split_file": "x.json", "augmentation": "configs/augmentation/geometric.yaml"},
           "training": {"epochs": 2}}
    out = expand_config(cfg)
    assert out["data"]["augmentation"]["name"] == "geometric"
    assert out["data"]["augmentation"]["transforms"][0]["type"] == "Rotate180"
    assert out["data"]["augmentation_file"] == "configs/augmentation/geometric.yaml"
    assert out["training"]["epochs"] == 2 and out["training"]["batch_size"] == 64
    assert cfg["data"]["augmentation"] == "configs/augmentation/geometric.yaml"   # wejście bez zmian
    assert expand_config(out) == out   # rozwinięta konfiguracja jest kompletna


def _run_cfg(split: Path) -> dict:
    return {"model": {"name": "simple_cnn", "channels": [8, 16]},
            "input": {"size": [32, 48]},
            "data": {"split_file": str(split), "augmentation": "configs/augmentation/full.yaml"},
            "training": {"epochs": 2, "batch_size": 2, "num_workers": 0, "amp": False,
                         "optimizer": {"name": "adamw", "lr": 1e-3}}}


def _check_run_dir(run_dir: Path, epochs: int) -> None:
    for name in ["config.yaml", "environment.json", "train.log", "metrics/training_log.csv",
                 "metrics/summary.json", "weights/best.pt"]:
        assert (run_dir / name).is_file(), name
    assert len(_log(run_dir)) == epochs
    saved = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    # w katalogu przebiegu konfiguracja pełna - polityka augmentacji wstawiona, nie ścieżka
    assert isinstance(saved["data"]["augmentation"], dict)
    assert saved["training"]["seed"] == 42


def test_train_run_creates_complete_run_dir(tmp_path):
    split = _write_split(tmp_path)
    run_dir, summary = train_run(_run_cfg(split), "test", "simple", root=tmp_path / "exp",
                                 device=CPU)
    assert run_dir.parent == tmp_path / "exp" and run_dir.name.endswith("_test_simple_s42")
    _check_run_dir(run_dir, 2)
    assert summary["epochs_run"] == 2


def test_saved_config_reproduces_run(tmp_path):
    split = _write_split(tmp_path)
    run_a, sum_a = train_run(_run_cfg(split), "test", "a", root=tmp_path / "exp", device=CPU)
    saved = yaml.safe_load((run_a / "config.yaml").read_text(encoding="utf-8"))
    run_b, sum_b = train_run(saved, "test", "b", root=tmp_path / "exp", device=CPU)
    # ten sam config i ziarno na CPU - ta sama strata walidacyjna
    assert sum_a["val_loss"] == pytest.approx(sum_b["val_loss"], rel=1e-5)


def test_script_main(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_classifier",
                                                  REPO_ROOT / "scripts" / "train_classifier.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)

    config = tmp_path / "cfg.yaml"
    cfg = _run_cfg(_write_split(tmp_path))
    cfg["training"]["epochs"] = 5
    config.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    assert script.main(["--config", str(config), "--epochs", "2", "--seed", "7",
                        "--experiment", "e00", "--augmentation", "configs/augmentation/none.yaml",
                        "--out", str(tmp_path / "exp"), "--device", "cpu"]) == 0
    (run_dir,) = (tmp_path / "exp").iterdir()
    assert run_dir.name.endswith("_e00_cfg_s7")
    saved = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    assert saved["training"]["epochs"] == 2 and saved["training"]["seed"] == 7
    assert saved["data"]["augmentation"]["name"] == "none"
