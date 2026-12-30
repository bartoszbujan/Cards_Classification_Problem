"""Pętla treningowa klasyfikatora - jedna dla wszystkich modeli i eksperymentów (F4-T7).

Konfiguracja to słownik z sekcjami ``model``, ``input``, ``data``, ``loss`` i ``training``
(pliki ``configs/classifier/*.yaml``). Pętla nie czyta plików konfiguracji; rozwinięciem
konfiguracji i katalogiem przebiegu zajmuje się ``scripts/train_classifier.py``.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, get_worker_info

from cardvision.classification.augment import build_augmentation
from cardvision.classification.dataset import CardDataset
from cardvision.classification.models import (
    CardNet,
    RankSuitLoss,
    build_model,
    count_parameters,
    predict_cards,
)
from cardvision.labels import NUM_RANKS
from cardvision.utils.experiment import REPO_ROOT, start_run
from cardvision.utils.seed import make_generator, seed_worker, set_seed

log = logging.getLogger(__name__)

TRAINING_DEFAULTS: dict[str, Any] = {
    "epochs": 50,
    "batch_size": 64,
    "num_workers": 4,
    "amp": True,
    "label_smoothing": 0.1,
    "optimizer": {"name": "adamw", "lr": 1e-4, "weight_decay": 1e-4},
    "scheduler": {"name": "cosine"},
    "early_stopping": {"monitor": "val_loss", "patience": 7},
    "freeze_epochs": 0,
    "freeze_lr": 1e-3,
    "seed": 42,
    "deterministic": False,
}


def training_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Sekcja ``training`` uzupełniona wartościami domyślnymi; nieznane klucze to błąd."""
    given = cfg.get("training") or {}
    unknown = set(given) - set(TRAINING_DEFAULTS)
    if unknown:
        raise ValueError(f"Nieznane klucze sekcji training: {sorted(unknown)}")
    out = {**TRAINING_DEFAULTS, **given}
    for key in ("optimizer", "scheduler", "early_stopping"):
        out[key] = {**TRAINING_DEFAULTS[key], **(given.get(key) or {})}
    if out["early_stopping"]["monitor"] not in ("val_loss", "val_acc"):
        raise ValueError(f"early_stopping.monitor: val_loss | val_acc, podano "
                         f"{out['early_stopping']['monitor']!r}")
    return out


def target_of(cfg: dict[str, Any]) -> str:
    return (cfg.get("input") or {}).get("target", "card")


def _repo_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def load_augmentation_config(aug: str | Path | dict[str, Any]) -> dict[str, Any]:
    """Polityka augmentacji podana ścieżką do YAML albo już rozwinięta w konfiguracji."""
    if isinstance(aug, dict):
        return aug
    path = _repo_path(aug)
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg.setdefault("name", path.stem)
    return cfg


def expand_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Konfiguracja bez odwołań do innych plików (sekcja 14.1): polityka augmentacji
    wstawiona w całości i sekcja ``training`` uzupełniona wartościami domyślnymi."""
    out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in cfg.items()}
    for key in ("augmentation", "val_augmentation"):
        aug = (out.get("data") or {}).get(key)
        if aug and not isinstance(aug, dict):
            out["data"][f"{key}_file"] = str(aug)
            out["data"][key] = load_augmentation_config(aug)
    out["training"] = training_config(cfg)
    return out


def _init_worker(worker_id: int) -> None:
    # albumentations ma własny generator; bez tego każdy worker losowałby te same augmentacje
    seed_worker(worker_id)
    info = get_worker_info()
    transform = getattr(info.dataset, "transform", None)
    if hasattr(transform, "set_seed"):
        transform.set_seed(torch.initial_seed() % 2**32)


def eval_transform(cfg: dict[str, Any]) -> dict[str, Any]:
    """Argumenty ``CardDataset`` dla ``val`` i ``test``: zwykle puste, bo oceniane są obrazy bez zmian.

    ``data.val_augmentation`` służy wariantom, których wejście wygląda inaczej niż obrazy zbioru (E5).
    """
    aug = cfg["data"].get("val_augmentation")
    if not aug:
        return {}
    return {"transform": build_augmentation(load_augmentation_config(aug)), "fixed_transform": True}


def make_loaders(cfg: dict[str, Any], device: torch.device | None = None
                 ) -> tuple[DataLoader, DataLoader]:
    """DataLoadery ``train`` (z augmentacją) i ``val`` (bez losowości) według konfiguracji."""
    train_cfg = training_config(cfg)
    inp, data = cfg.get("input") or {}, cfg["data"]
    seed = train_cfg["seed"]
    common = {
        "target": target_of(cfg),
        "size": tuple(inp.get("size", (160, 224))),
        "resize_mode": inp.get("resize_mode", "resize"),
        "normalization": inp.get("normalization", "imagenet"),
    }
    aug = data.get("augmentation")
    transform = build_augmentation(load_augmentation_config(aug), seed=seed) if aug else None
    split_file = _repo_path(data["split_file"])
    train_ds = CardDataset(split_file, "train", transform=transform, **common)
    val_ds = CardDataset(split_file, "val", **eval_transform(cfg), **common)

    workers = train_cfg["num_workers"]
    loader_args = {
        "batch_size": train_cfg["batch_size"],
        "num_workers": workers,
        "pin_memory": device is not None and device.type == "cuda",
        # uruchamianie workerów od nowa co epokę kosztuje na Windowsie kilka sekund
        "persistent_workers": workers > 0,
        "worker_init_fn": _init_worker if workers > 0 else None,
    }
    train = DataLoader(train_ds, shuffle=True, drop_last=len(train_ds) > train_cfg["batch_size"],
                       generator=make_generator(seed), **loader_args)
    val = DataLoader(val_ds, shuffle=False, **loader_args)
    return train, val


def make_loss(cfg: dict[str, Any]) -> nn.Module:
    smoothing = training_config(cfg)["label_smoothing"]
    if target_of(cfg) == "rank_suit":
        return RankSuitLoss(label_smoothing=smoothing, **(cfg.get("loss") or {}))
    if cfg.get("loss"):
        raise ValueError("sekcja loss dotyczy tylko modelu z dwiema głowami (target: rank_suit)")
    return nn.CrossEntropyLoss(label_smoothing=smoothing)


def make_optimizer(params, opt_cfg: dict[str, Any], lr: float | None = None
                   ) -> torch.optim.Optimizer:
    params = [p for p in params if p.requires_grad]
    lr = opt_cfg["lr"] if lr is None else lr
    name = opt_cfg["name"]
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=opt_cfg.get("weight_decay", 0.0))
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=opt_cfg.get("momentum", 0.9),
                               weight_decay=opt_cfg.get("weight_decay", 0.0))
    raise ValueError(f"Nieznany optymalizator {name!r}; dostępne: adamw, sgd")


def make_scheduler(optimizer: torch.optim.Optimizer, sched_cfg: dict[str, Any], epochs: int):
    """Harmonogram krokowany raz na epokę; ``None`` oznacza stały LR."""
    name = sched_cfg["name"]
    if name == "none":
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    raise ValueError(f"Nieznany harmonogram {name!r}; dostępne: cosine, none")


def _to(batch, device: torch.device):
    if isinstance(batch, (tuple, list)):
        return type(batch)(_to(b, device) for b in batch)
    return batch.to(device, non_blocking=True)


def run_epoch(model: nn.Module, loader: DataLoader, loss_fn: nn.Module, target: str,
              device: torch.device, optimizer: torch.optim.Optimizer | None = None,
              scaler: torch.amp.GradScaler | None = None, amp: bool = False) -> dict[str, float]:
    """Jedna epoka treningu (z ``optimizer``) albo ewaluacji (bez); zwraca średnie metryki."""
    training = optimizer is not None
    model.train(training)
    sums: dict[str, float] = {}
    n = 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = _to(x, device), _to(y, device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                out = model(x)
                parts = (loss_fn.components(out, y) if isinstance(loss_fn, RankSuitLoss)
                         else {"loss": loss_fn(out, y)})
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(parts["loss"]).backward()
                scaler.step(optimizer)
                scaler.update()

            b = len(x)
            n += b
            batch_metrics = {k: v.item() for k, v in parts.items()}
            if target == "rank_suit":
                rank_t, suit_t = y
                rank_logits, suit_logits = out
                batch_metrics["rank_acc"] = (rank_logits.argmax(1) == rank_t).float().mean().item()
                batch_metrics["suit_acc"] = (suit_logits.argmax(1) == suit_t).float().mean().item()
                cards = suit_t * NUM_RANKS + rank_t   # kolejność z labels.py
                batch_metrics["acc"] = (predict_cards(out) == cards).float().mean().item()
            else:
                batch_metrics["acc"] = (out.argmax(1) == y).float().mean().item()
            for k, v in batch_metrics.items():
                sums[k] = sums.get(k, 0.0) + v * b
    return {k: v / max(n, 1) for k, v in sums.items()}


class _CsvLog:
    """Log po każdej epoce; zapis od razu, żeby postęp był widoczny w trakcie treningu."""

    def __init__(self, path: Path):
        self.path = path
        self.fields: list[str] | None = None

    def write(self, row: dict[str, Any]) -> None:
        if self.fields is None:
            self.fields = list(row)
            with open(self.path, "w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, self.fields).writeheader()
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, self.fields).writerow(row)


def _is_better(value: float, best: float | None, monitor: str) -> bool:
    if best is None:
        return True
    return value < best if monitor == "val_loss" else value > best


def fit(model: CardNet, train_loader: DataLoader, val_loader: DataLoader,
        cfg: dict[str, Any], run_dir: str | Path, device: torch.device | None = None
        ) -> dict[str, Any]:
    """Trening z walidacją po każdej epoce, early stopping i zapisem najlepszych wag.

    Wyniki w ``run_dir``: ``metrics/training_log.csv``, ``metrics/summary.json``,
    ``weights/best.pt``. Po zakończeniu model ma wczytane najlepsze wagi.
    """
    train_cfg = training_config(cfg)
    run_dir = Path(run_dir)
    (run_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (run_dir / "weights").mkdir(parents=True, exist_ok=True)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    target = target_of(cfg)
    loss_fn = make_loss(cfg).to(device)
    amp = train_cfg["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    epochs = train_cfg["epochs"]
    monitor = train_cfg["early_stopping"]["monitor"]
    patience = train_cfg["early_stopping"]["patience"]

    # warm-up z sekcji 8.3: najpierw sama głowa, potem cała sieć z niższym LR;
    # model zamrożony w konfiguracji (wariant b w E2) zostaje zamrożony do końca
    warmup = 0 if model.backbone_frozen else min(train_cfg["freeze_epochs"], epochs)
    if warmup:
        model.freeze_backbone(True)
        optimizer = make_optimizer(model.parameters(), train_cfg["optimizer"],
                                   lr=train_cfg["freeze_lr"])
        scheduler = None
    else:
        optimizer = make_optimizer(model.parameters(), train_cfg["optimizer"])
        scheduler = make_scheduler(optimizer, train_cfg["scheduler"], epochs)

    csv_log = _CsvLog(run_dir / "metrics" / "training_log.csv")
    best_path = run_dir / "weights" / "best.pt"
    best_value, best_epoch, best_metrics = None, 0, {}
    since_best = 0
    epoch_times = []
    stopped_early = False
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        if warmup and epoch == warmup + 1:
            model.freeze_backbone(False)
            optimizer = make_optimizer(model.parameters(), train_cfg["optimizer"])
            scheduler = make_scheduler(optimizer, train_cfg["scheduler"], epochs - warmup)
            log.info("Koniec warm-upu po %d epokach - odmrożenie kręgosłupa", warmup)

        lr = optimizer.param_groups[0]["lr"]
        t0 = time.perf_counter()
        train_m = run_epoch(model, train_loader, loss_fn, target, device, optimizer, scaler, amp)
        val_m = run_epoch(model, val_loader, loss_fn, target, device, amp=amp)
        if scheduler is not None:
            scheduler.step()
        epoch_time = time.perf_counter() - t0
        epoch_times.append(epoch_time)

        row = {"epoch": epoch, "lr": lr, "frozen": int(model.backbone_frozen)}
        row.update({f"train_{k}": v for k, v in train_m.items()})
        row.update({f"val_{k}": v for k, v in val_m.items()})
        row["time_s"] = round(epoch_time, 2)
        csv_log.write(row)

        value = row[monitor]
        improved = _is_better(value, best_value, monitor)
        if improved:
            best_value, best_epoch, since_best = value, epoch, 0
            best_metrics = {k: v for k, v in row.items() if k.startswith("val_")}
            torch.save({"model": model.state_dict(), "epoch": epoch, monitor: value,
                        "config": cfg}, best_path)
        else:
            since_best += 1
        log.info("epoka %d/%d  train_loss %.4f  train_acc %.4f  val_loss %.4f  val_acc %.4f  "
                 "%.1f s%s", epoch, epochs, row["train_loss"], row["train_acc"],
                 row["val_loss"], row["val_acc"], epoch_time, "  *" if improved else "")
        if math.isnan(row["train_loss"]):
            raise FloatingPointError(f"Strata NaN w epoce {epoch}")
        if since_best >= patience:
            stopped_early = True
            log.info("Early stopping: %d epok bez poprawy %s", patience, monitor)
            break

    total_time = time.perf_counter() - t_start
    model.load_state_dict(torch.load(best_path, map_location=device)["model"])
    if warmup and model.backbone_frozen:
        model.freeze_backbone(False)   # trening skończył się w trakcie warm-upu

    summary = {
        "best_epoch": best_epoch,
        "epochs_run": len(epoch_times),
        "stopped_early": stopped_early,
        "monitor": monitor,
        **best_metrics,
        "train_time_s": round(total_time, 1),
        "mean_epoch_time_s": round(sum(epoch_times) / len(epoch_times), 2),
        "parameters": count_parameters(model),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "amp": amp,
    }
    (run_dir / "metrics" / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def train_run(cfg: dict[str, Any], experiment: str, variant: str,
              root: str | Path | None = None, device: torch.device | None = None
              ) -> tuple[Path, dict[str, Any]]:
    """Pełny przebieg: ziarno, katalog w ``experiments/`` z konfiguracją i środowiskiem,
    trening. Zwraca katalog przebiegu i podsumowanie."""
    cfg = expand_config(cfg)
    train_cfg = cfg["training"]
    set_seed(train_cfg["seed"], train_cfg["deterministic"])
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dir = start_run(experiment, variant, train_cfg["seed"], cfg, root)
    handler = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    log.addHandler(handler)
    try:
        log.info("Przebieg %s, urządzenie %s", run_dir.name, device)
        model = build_model(cfg["model"])
        train_loader, val_loader = make_loaders(cfg, device)
        summary = fit(model, train_loader, val_loader, cfg, run_dir, device)
        log.info("Najlepsza epoka %d: val_loss %.4f, val_acc %.4f, czas %.0f s",
                 summary["best_epoch"], summary["val_loss"], summary["val_acc"],
                 summary["train_time_s"])
    finally:
        log.removeHandler(handler)
        handler.close()
    return run_dir, summary
