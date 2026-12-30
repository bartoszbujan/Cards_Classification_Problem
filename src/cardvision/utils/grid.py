"""Siatka przebiegów eksperymentu z jednego pliku YAML (F9-T1).

Definicja ``configs/experiments/eNN_*.yaml`` podaje konfigurację bazową, ziarna i warianty.
Wariant może mieć własną bazę (``base``) i nadpisane parametry (``set``), np.
``input.size: [91, 128]``. ``reuse`` wymienia eksperymenty, z których wolno wziąć gotowy
przebieg o tej samej konfiguracji - wspólny punkt odniesienia jest wtedy trenowany raz.
``evaluate`` to zbiory do oceny każdego przebiegu, a ``report`` opisuje tabelę i wykresy
(``evaluation/report.py``).

Wariant z polem ``pair: {rank: nazwa, suit: nazwa}`` nie jest trenowany: powstaje z dwóch
wcześniejszych wariantów. Same części nie rozpoznają kart, więc nie są oceniane.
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
VARIANT_KEYS = {"name", "label", "base", "set", "pair"}

# klucze poprawne, choć pliki bazowe ich nie wymieniają, bo używają wartości domyślnych
OPTIONAL_KEYS = {"input.target", "input.resize_mode", "loss.rank_weight", "loss.suit_weight",
                 "model.multihead", "data.val_augmentation"}


@dataclass(frozen=True)
class PlannedRun:
    variant: str
    seed: int
    config: dict[str, Any]
    part: bool = False                              # część pary, bez własnej oceny
    pair: dict[str, dict[str, Any]] | None = None   # konfiguracje modeli figury i koloru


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

    names, trained = [], set()
    for variant in definition["variants"]:
        _check_keys(variant, VARIANT_KEYS, "wariant")
        if not variant.get("name"):
            raise ValueError("Wariant bez nazwy")
        pair = variant.get("pair")
        if pair is not None:
            if set(pair) != {"rank", "suit"} or not set(pair.values()) <= trained:
                raise ValueError(f"Para {variant['name']!r}: rank i suit muszą wskazywać "
                                 "wcześniejsze trenowane warianty")
            if variant.get("base") or variant.get("set"):
                raise ValueError(f"Para {variant['name']!r} nie ma własnych parametrów")
        elif not (variant.get("base") or definition.get("base")):
            raise ValueError(f"Wariant {variant['name']!r} nie ma konfiguracji bazowej")
        else:
            trained.add(variant["name"])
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


def _pair_config(rank: dict[str, Any], suit: dict[str, Any]) -> dict[str, Any]:
    """Konfiguracja pary; części mogą się różnić tylko celem i modelem."""
    def common(config):
        rest = {k: v for k, v in config.items() if k != "model"}
        return {**rest, "input": {k: v for k, v in config["input"].items() if k != "target"}}

    if common(rank) != common(suit):
        raise ValueError("Modele figury i koloru mają różne dane, wejście albo protokół uczenia")
    config = copy.deepcopy(rank)
    config["model"] = {"name": "rank_suit_pair", "rank": copy.deepcopy(rank["model"]),
                       "suit": copy.deepcopy(suit["model"])}
    config["input"]["target"] = "rank_suit"
    return config


def plan_runs(definition: dict[str, Any], epochs: int | None = None) -> list[PlannedRun]:
    """Wszystkie pary ziarno-wariant.

    Najpierw komplet wariantów dla pierwszego ziarna: po przerwaniu siatki zostaje pełne
    porównanie na mniejszej liczbie ziaren, a nie komplet ziaren dla części wariantów.
    """
    runs = []
    parts = {name for v in definition["variants"] for name in (v.get("pair") or {}).values()}
    for seed in definition["seeds"]:
        planned: dict[str, dict[str, Any]] = {}
        for variant in definition["variants"]:
            if variant.get("pair"):
                pair = {k: planned[name] for k, name in variant["pair"].items()}
                runs.append(PlannedRun(variant["name"], seed,
                                       _pair_config(pair["rank"], pair["suit"]), pair=pair))
                continue
            base = _read_yaml(variant.get("base") or definition["base"])
            config = apply_overrides(base, variant.get("set") or {})
            training = config.setdefault("training", {})
            training["seed"] = seed
            if epochs is not None:
                training["epochs"] = epochs
            planned[variant["name"]] = config
            runs.append(PlannedRun(variant["name"], seed, config, part=variant["name"] in parts))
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
