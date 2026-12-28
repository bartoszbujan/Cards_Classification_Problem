"""Siatka przebiegów eksperymentu z jednego pliku YAML (F9-T1).

Definicja ``configs/experiments/eNN_*.yaml`` podaje konfigurację bazową, ziarna i warianty.
Wariant może mieć własną bazę (``base``) i nadpisane parametry (``set``), np.
``input.size: [91, 128]``. ``reuse`` wymienia eksperymenty, z których wolno wziąć gotowy
przebieg o tej samej konfiguracji - wspólny punkt odniesienia jest wtedy trenowany raz.
``evaluate`` to zbiory do oceny każdego przebiegu, a ``report`` opisuje tabelę i wykresy
(``evaluation/report.py``).
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from cardvision.utils.experiment import REPO_ROOT, _slug

DEFINITION_KEYS = {"experiment", "description", "base", "seeds", "variants", "reuse",
                   "evaluate", "report"}
VARIANT_KEYS = {"name", "label", "base", "set"}

# klucze poprawne, choć pliki bazowe ich nie wymieniają, bo używają wartości domyślnych
OPTIONAL_KEYS = {"input.target", "input.resize_mode", "loss.rank_weight", "loss.suit_weight",
                 "model.multihead"}


@dataclass(frozen=True)
class PlannedRun:
    variant: str
    seed: int
    config: dict[str, Any]


def _check_keys(given: dict[str, Any], allowed: set[str], where: str) -> None:
    unknown = set(given) - allowed
    if unknown:
        raise ValueError(f"Nieznane klucze ({where}): {sorted(unknown)}")


def _read_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = REPO_ROOT / path
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_definition(path: str | Path) -> dict[str, Any]:
    """Definicja eksperymentu ze sprawdzonymi kluczami i nazwami wariantów."""
    definition = _read_yaml(path)
    _check_keys(definition, DEFINITION_KEYS, "definicja eksperymentu")
    for key in ("experiment", "seeds", "variants"):
        if not definition.get(key):
            raise ValueError(f"Definicja eksperymentu bez pola {key!r}")
    if len(set(definition["seeds"])) != len(definition["seeds"]):
        raise ValueError(f"Powtórzone ziarna: {definition['seeds']}")

    names = []
    for variant in definition["variants"]:
        _check_keys(variant, VARIANT_KEYS, "wariant")
        if not variant.get("name"):
            raise ValueError("Wariant bez nazwy")
        if not (variant.get("base") or definition.get("base")):
            raise ValueError(f"Wariant {variant['name']!r} nie ma konfiguracji bazowej")
        names.append(_slug(variant["name"]))
    if len(set(names)) != len(names):
        raise ValueError(f"Powtórzone nazwy wariantów: {names}")
    eval_sets(definition)
    return definition


def eval_sets(definition: dict[str, Any]) -> list[tuple[str, str | None]]:
    """Zbiory do oceny jako pary (część, plik podziału); ``None`` to plik z konfiguracji przebiegu."""
    sets = []
    for entry in definition.get("evaluate") or []:
        if isinstance(entry, str):
            entry = {"split": entry}
        _check_keys(entry, {"split", "split_file"}, "evaluate")
        if not entry.get("split"):
            raise ValueError(f"Zbiór do oceny bez pola 'split': {entry}")
        sets.append((entry["split"], entry.get("split_file")))
    return sets


def load_eval(run_dir: Path, name: str, split_file: str | None = None) -> dict[str, Any] | None:
    """Zapisana ocena przebiegu albo ``None``, gdy jej brak lub dotyczy innej wersji zbioru."""
    path = Path(run_dir) / "metrics" / f"eval_{name}.json"
    if not path.is_file():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    if split_file and result.get("split_file") != Path(split_file).name:
        return None
    return result


def apply_overrides(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Kopia konfiguracji z podmienionymi wartościami; klucze w postaci ``sekcja.parametr``.

    Klucz spoza konfiguracji bazowej to błąd: literówka dałaby wariant identyczny z bazą.
    """
    out = copy.deepcopy(config)
    for dotted, value in overrides.items():
        *parents, last = dotted.split(".")
        node = out
        for key in parents:
            if key not in node and dotted in OPTIONAL_KEYS:
                node[key] = {}
            node = node.get(key)
            if not isinstance(node, dict):
                raise ValueError(f"Nieznany parametr {dotted!r}")
        if last not in node and dotted not in OPTIONAL_KEYS:
            raise ValueError(f"Nieznany parametr {dotted!r}")
        node[last] = copy.deepcopy(value)
    return out


def plan_runs(definition: dict[str, Any], epochs: int | None = None) -> list[PlannedRun]:
    """Wszystkie pary ziarno-wariant.

    Najpierw komplet wariantów dla pierwszego ziarna: po przerwaniu siatki zostaje pełne
    porównanie na mniejszej liczbie ziaren, a nie komplet ziaren dla części wariantów.
    """
    runs = []
    for seed in definition["seeds"]:
        for variant in definition["variants"]:
            base = _read_yaml(variant.get("base") or definition["base"])
            config = apply_overrides(base, variant.get("set") or {})
            training = config.setdefault("training", {})
            training["seed"] = seed
            if epochs is not None:
                training["epochs"] = epochs
            runs.append(PlannedRun(variant["name"], seed, config))
    return runs


def _normalized(config: dict[str, Any]) -> dict[str, Any]:
    # ta sama postać co po odczycie z config.yaml (np. krotki zamienione na listy)
    return yaml.safe_load(yaml.safe_dump(config, allow_unicode=True))


def find_completed(config: dict[str, Any], experiments: list[str], root: str | Path | None = None
                   ) -> Path | None:
    """Najnowszy ukończony przebieg podanych eksperymentów o identycznej konfiguracji.

    ``config`` musi być rozwinięta (``expand_config``), tak jak zapisana w katalogu przebiegu.
    Przebieg jest ukończony, gdy ma ``summary.json`` - powstaje dopiero po ostatniej epoce.
    """
    root = Path(root) if root is not None else REPO_ROOT / "experiments"
    wanted = _normalized(config)
    found = []
    for name in experiments:
        for run_dir in root.glob(f"????-??-??_{_slug(name)}_*"):
            saved = run_dir / "config.yaml"
            if not ((run_dir / "metrics" / "summary.json").is_file() and saved.is_file()):
                continue
            if yaml.safe_load(saved.read_text(encoding="utf-8")) == wanted:
                found.append(run_dir)
    return max(found, key=lambda p: (p / "metrics" / "summary.json").stat().st_mtime, default=None)
