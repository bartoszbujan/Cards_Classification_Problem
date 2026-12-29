"""Złożenie modelu figury i modelu koloru w jeden klasyfikator kart (wariant B w E3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from cardvision.classification.models import build_model, count_parameters
from cardvision.classification.train import expand_config
from cardvision.utils.experiment import start_run


def build_pair_run(config: dict[str, Any], parts: dict[str, Path], experiment: str, variant: str,
                   root: str | Path | None = None) -> tuple[Path, dict[str, Any]]:
    """Katalog przebiegu z wagami obu modeli; dalej używany jak zwykły przebieg.

    ``parts`` to ukończone przebiegi ``rank`` i ``suit``. Czas treningu jest sumą obu.
    """
    config = expand_config(config)
    model = build_model(config["model"])
    summaries = {}
    for name in ("rank", "suit"):
        state = torch.load(parts[name] / "weights" / "best.pt", map_location="cpu")
        target = state["config"]["input"].get("target")
        if target != name:   # zamiana modeli dałaby poprawne kształty i błędne karty
            raise ValueError(f"{parts[name].name}: cel {target!r}, oczekiwany {name!r}")
        getattr(model, name).load_state_dict(state["model"])
        summaries[name] = json.loads(
            (parts[name] / "metrics" / "summary.json").read_text(encoding="utf-8"))

    run_dir = start_run(experiment, variant, config["training"]["seed"], config, root)
    torch.save({"model": model.state_dict(), "config": config}, run_dir / "weights" / "best.pt")
    summary = {
        "parts": {name: path.name for name, path in parts.items()},
        "train_time_s": round(sum(s["train_time_s"] for s in summaries.values()), 1),
        "parameters": count_parameters(model),
    }
    (run_dir / "metrics" / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return run_dir, summary
