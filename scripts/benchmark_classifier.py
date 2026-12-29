"""Czas klasyfikacji jednej karty dla wariantów eksperymentu (F9-T2).

Mierzone jest całe ``TorchCardClassifier.predict`` - preprocessing, sieć i softmax - dla jednego
wycinka naraz, bez wczytania pliku. Czas nie zależy od wartości wag, więc z każdego wariantu
brany jest jeden przebieg. Wynik trafia do ``experiments/<eksperyment>/inference_time.json``:
czasy są porównywalne tylko w obrębie jednego pomiaru, więc przebieg wzięty z innego
eksperymentu jest mierzony na nowo i zachowuje tam swój wcześniejszy wynik.

Uruchamiać na nieobciążonym komputerze, nie w trakcie treningu.

    python scripts/benchmark_classifier.py --config configs/experiments/e00_smoke.yaml \\
        --root data/interim/runs
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from cardvision.classification.base import TorchCardClassifier
from cardvision.classification.dataset import load_split
from cardvision.classification.train import expand_config
from cardvision.io.image_source import read_image
from cardvision.utils.experiment import REPO_ROOT
from cardvision.utils.grid import find_completed, load_definition, plan_runs


def pick_runs(definition: dict, root: Path) -> tuple[dict[str, Path], list[str]]:
    """Pierwszy ukończony przebieg każdego wariantu i lista wariantów bez przebiegu."""
    sources = [definition["experiment"], *(definition.get("reuse") or [])]
    picked: dict[str, Path] = {}
    for run in plan_runs(definition):
        if not run.part and run.variant not in picked:
            run_dir = find_completed(expand_config(run.config), sources, root)
            if run_dir is not None:
                picked[run.variant] = run_dir
    wanted = dict.fromkeys(run.variant for run in plan_runs(definition) if not run.part)
    return picked, [name for name in wanted if name not in picked]


def peak_memory_mb(run_dir: Path, image: np.ndarray) -> float:
    """Szczyt pamięci GPU zajętej przez model i klasyfikację jednej karty."""
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    model = TorchCardClassifier(run_dir / "weights" / "best.pt", "cuda")
    # dopiero po wczytaniu: przez chwilę na GPU są dwie kopie wag (plik i model)
    torch.cuda.reset_peak_memory_stats()
    model.predict([image])
    return (torch.cuda.max_memory_allocated() - before) / 2**20


def measure(models: dict[str, TorchCardClassifier], images: list[np.ndarray], repeats: int,
            warmup: int) -> dict[str, list[float]]:
    """Czasy w ms. Warianty na zmianę w każdym powtórzeniu, żeby chwilowe obciążenie
    komputera albo nagrzanie nie obciążyło tylko jednego z nich."""
    for model in models.values():
        for i in range(warmup):
            model.predict([images[i % len(images)]])
    times: dict[str, list[float]] = {name: [] for name in models}
    for _ in range(repeats):
        for name, model in models.items():
            model.predict([images[0]])   # pierwsze wywołanie po zmianie modelu jest wolniejsze
            for image in images:
                start = time.perf_counter()
                model.predict([image])   # wynik jest na CPU, więc GPU skończyło pracę
                times[name].append((time.perf_counter() - start) * 1000)
    return times


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="definicja eksperymentu")
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "experiments")
    parser.add_argument("--devices", nargs="+", choices=("cuda", "cpu"),
                        default=["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"])
    parser.add_argument("--images", type=int, default=50, help="liczba wycinków ze zbioru val")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args(argv)

    definition = load_definition(args.config)
    picked, missing = pick_runs(definition, args.root)
    if missing:
        print("Warianty bez ukończonego przebiegu: " + ", ".join(missing))
    if not picked:
        return 1
    first = plan_runs(definition)[0].config
    split_file = Path(first["data"]["split_file"])
    root, entries = load_split(split_file if split_file.is_absolute() else REPO_ROOT / split_file, "val")
    step = max(1, len(entries) // args.images)
    images = [read_image(root / e["file"]) for e in entries[::step][:args.images]]

    results: dict[str, dict] = {name: {} for name in picked}
    for device in args.devices:
        memory = {n: peak_memory_mb(d, images[0]) if device == "cuda" else None
                  for n, d in picked.items()}
        models = {n: TorchCardClassifier(d / "weights" / "best.pt", device)
                  for n, d in picked.items()}
        hardware = torch.cuda.get_device_name() if device == "cuda" else platform.processor()
        for name, t in measure(models, images, args.repeats, args.warmup).items():
            results[name][device] = {
                "median_ms": float(np.median(t)), "mean_ms": float(np.mean(t)),
                "p95_ms": float(np.percentile(t, 95)), "n": len(t),
                "peak_memory_mb": memory[name], "hardware": hardware,
                "cpu_threads": torch.get_num_threads(),
                "measured": datetime.now().isoformat(timespec="seconds")}
            print(f"{device:4s} {name:24s} mediana {np.median(t):6.2f} ms  "
                  f"p95 {np.percentile(t, 95):6.2f} ms"
                  + (f"  pamięć {memory[name]:.0f} MB" if memory[name] is not None else ""))
        del models

    path = args.root / definition["experiment"] / "inference_time.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    for name, run_dir in picked.items():
        # pomiar tylko na jednym urządzeniu nie kasuje wcześniejszego z drugiego
        saved[name] = {**saved.get(name, {}), "run": run_dir.name, **results[name]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
