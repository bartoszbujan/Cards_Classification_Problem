"""Katalog przebiegu eksperymentu: konfiguracja i opis środowiska (sekcja 14.1 planu).

Każde uruchomienie dostaje katalog ``experiments/<data>_<eksperyment>_<wariant>_s<ziarno>/``
z plikami ``config.yaml`` i ``environment.json`` oraz podkatalogami na metryki,
wykresy i wagi.
"""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
from datetime import date, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]

RUN_SUBDIRS = ("metrics", "plots", "weights")

# biblioteki, których wersje trafiają do environment.json
TRACKED_PACKAGES = (
    "torch", "torchvision", "ultralytics", "numpy", "opencv-python", "albumentations",
    "scikit-learn", "pandas", "matplotlib", "pyyaml", "imagehash", "pyside6",
)


def _slug(text: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9-]+", "-", str(text)).strip("-").lower()
    if not slug:
        raise ValueError(f"Pusta nazwa po oczyszczeniu: {text!r}")
    return slug


def run_dir_name(experiment: str, variant: str, seed: int, day: date | None = None) -> str:
    """Nazwa katalogu przebiegu, np. ``2026-12-13_e01_resnet18_s42``."""
    day = day or date.today()
    return f"{day.isoformat()}_{_slug(experiment)}_{_slug(variant)}_s{seed}"


def create_run_dir(
    experiment: str,
    variant: str,
    seed: int,
    root: str | Path | None = None,
    day: date | None = None,
) -> Path:
    """Tworzy katalog przebiegu z podkatalogami.

    Istniejący katalog nigdy nie jest nadpisywany - kolejne uruchomienie tego samego dnia
    dostaje sufiks ``_2``, ``_3`` itd.
    """
    root = Path(root) if root is not None else REPO_ROOT / "experiments"
    base = run_dir_name(experiment, variant, seed, day)
    run_dir = root / base
    counter = 2
    while run_dir.exists():
        run_dir = root / f"{base}_{counter}"
        counter += 1

    run_dir.mkdir(parents=True)
    for sub in RUN_SUBDIRS:
        (run_dir / sub).mkdir()
    return run_dir


def save_config(run_dir: Path, config: dict[str, Any]) -> Path:
    """Zapisuje pełną konfigurację przebiegu do ``config.yaml``."""
    path = Path(run_dir) / "config.yaml"
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
    return path


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        result = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _package_versions() -> dict[str, str | None]:
    versions = {}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _gpu_info() -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpu_name": None,
        "driver_version": None,
    }
    if info["cuda_available"]:
        info["gpu_name"] = torch.cuda.get_device_name(0)
        driver = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
        info["driver_version"] = driver.splitlines()[0] if driver else None
    return info


def _git_info(repo: Path, exclude: Path | None = None) -> dict[str, Any]:
    """Commit i stan repozytorium; ``exclude`` to katalog pomijany przy sprawdzaniu zmian.

    Katalog przebiegu powstaje przed zapisem środowiska, więc bez wykluczenia każdy nowy
    przebieg w ``experiments/`` sam oznaczałby repozytorium jako zmienione.
    """
    commit = _run(["git", "rev-parse", "HEAD"], cwd=repo)
    cmd = ["git", "status", "--porcelain"]
    if exclude is not None:
        try:
            rel = Path(exclude).resolve().relative_to(Path(repo).resolve())
            cmd += ["--", ".", f":(exclude){rel.as_posix()}"]
        except ValueError:
            pass   # katalog poza repozytorium i tak nie wpływa na jego stan
    status = _run(cmd, cwd=repo)
    return {
        "commit": commit,
        # None = nie udało się sprawdzić (np. brak gita)
        "dirty": None if status is None else bool(status),
    }


def collect_environment(repo: Path | None = None, exclude: Path | None = None) -> dict[str, Any]:
    """Zbiera opis środowiska: Python, wersje bibliotek, GPU, sterownik i stan repozytorium."""
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": _package_versions(),
        "gpu": _gpu_info(),
        "git": _git_info(repo or REPO_ROOT, exclude),
    }


def save_environment(run_dir: Path, repo: Path | None = None) -> Path:
    """Zapisuje opis środowiska do ``environment.json``; katalog przebiegów nie liczy się jako zmiana."""
    path = Path(run_dir) / "environment.json"
    env = collect_environment(repo, exclude=Path(run_dir).parent)
    path.write_text(json.dumps(env, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def start_run(
    experiment: str,
    variant: str,
    seed: int,
    config: dict[str, Any],
    root: str | Path | None = None,
) -> Path:
    """Tworzy katalog przebiegu i od razu zapisuje w nim konfigurację oraz środowisko."""
    run_dir = create_run_dir(experiment, variant, seed, root)
    save_config(run_dir, config)
    save_environment(run_dir)
    return run_dir
