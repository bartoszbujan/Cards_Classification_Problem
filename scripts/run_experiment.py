"""Uruchomienie siatki wariantów i ziaren z definicji eksperymentu (F9-T1).

Przebiegi już ukończone są pomijane, więc po przerwie wystarczy powtórzyć polecenie.

    python scripts/run_experiment.py --config configs/experiments/e00_smoke.yaml --dry-run
    python scripts/run_experiment.py --config configs/experiments/e00_smoke.yaml \\
        --out data/interim/runs      # próba poza experiments/
"""

from __future__ import annotations

import argparse
import gc
import logging
from pathlib import Path

import torch

from cardvision.classification.train import expand_config, train_run
from cardvision.utils.grid import find_completed, load_definition, plan_runs

log = logging.getLogger("run_experiment")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="definicja eksperymentu")
    parser.add_argument("--dry-run", action="store_true",
                        help="tylko lista przebiegów, bez treningu")
    parser.add_argument("--epochs", type=int, help="nadpisuje training.epochs wszystkich wariantów")
    parser.add_argument("--out", type=Path, help="katalog nadrzędny przebiegów; domyślnie experiments/")
    parser.add_argument("--device", help="np. cuda, cpu; domyślnie cuda, jeśli dostępna")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    definition = load_definition(args.config)
    experiment = definition["experiment"]
    sources = [experiment, *(definition.get("reuse") or [])]
    # rozwinięcie wszystkich konfiguracji na starcie - błąd w ostatnim wariancie
    # ma wyjść od razu, a nie po kilku godzinach treningu
    runs = [(run, expand_config(run.config)) for run in plan_runs(definition, args.epochs)]
    device = torch.device(args.device) if args.device else None

    counts = {"wykonane": 0, "pominięte": 0, "do wykonania": 0, "błędy": 0}
    failed = []
    for i, (run, config) in enumerate(runs, 1):
        label = f"[{i}/{len(runs)}] {run.variant} s{run.seed}"
        done = find_completed(config, sources, args.out)
        if done is not None:
            counts["pominięte"] += 1
            print(f"{label}: gotowy, {done.name}", flush=True)
            continue
        if args.dry_run:
            counts["do wykonania"] += 1
            print(f"{label}: do wykonania", flush=True)
            continue

        print(f"{label}: start", flush=True)
        try:
            run_dir, summary = train_run(run.config, experiment, run.variant,
                                         root=args.out, device=device)
        except Exception:
            # jeden nieudany wariant nie zatrzymuje siatki zostawionej na noc
            log.exception("%s: przebieg nieudany", label)
            counts["błędy"] += 1
            failed.append(f"{run.variant} s{run.seed}")
        else:
            counts["wykonane"] += 1
            print(f"{label}: val_acc {summary['val_acc']:.4f}, {summary['train_time_s']:.0f} s, "
                  f"{run_dir.name}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"{experiment}: " + ", ".join(f"{k} {v}" for k, v in counts.items() if v))
    if failed:
        print("Nieudane: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
