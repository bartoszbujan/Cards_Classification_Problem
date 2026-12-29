"""Uruchomienie siatki wariantów i ziaren z definicji eksperymentu (F9-T1).

Po treningu przebieg jest oceniany na zbiorach z pola ``evaluate``. Gotowe treningi i oceny
są pomijane, więc po przerwie wystarczy powtórzyć polecenie.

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

from cardvision.classification.evaluate import eval_name, evaluate_run
from cardvision.classification.pair import build_pair_run
from cardvision.classification.train import expand_config, train_run
from cardvision.utils.grid import eval_sets, find_completed, load_definition, load_eval, plan_runs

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

    counts = {"wytrenowane": 0, "złożone": 0, "gotowe": 0, "do treningu": 0, "do złożenia": 0,
              "ocenione": 0, "do oceny": 0,
              "błędy": 0}
    failed = []
    for i, (run, config) in enumerate(runs, 1):
        label = f"[{i}/{len(runs)}] {run.variant} s{run.seed}"
        run_dir = find_completed(config, sources, args.out)
        missing = [(split, file) for split, file in ([] if run.part else eval_sets(definition))
                   if run_dir is None or load_eval(run_dir, eval_name(split, file), file) is None]
        if run_dir is not None:
            counts["gotowe"] += 1
            print(f"{label}: gotowy, {run_dir.name}", flush=True)
        if args.dry_run:
            work = "złożenie" if run.pair else "trening"
            counts["do złożenia" if run.pair else "do treningu"] += run_dir is None
            counts["do oceny"] += len(missing)
            todo = ([work] if run_dir is None else []) + [
                f"ocena {eval_name(*m)}" for m in missing]
            if todo:
                print(f"{label}: do wykonania: {', '.join(todo)}", flush=True)
            continue

        try:
            if run_dir is None and run.pair:
                parts = {k: find_completed(expand_config(c), sources, args.out)
                         for k, c in run.pair.items()}
                if None in parts.values():
                    raise RuntimeError("brak ukończonych modeli figury i koloru")
                run_dir, _ = build_pair_run(run.config, parts, experiment, run.variant, args.out)
                counts["złożone"] += 1
                print(f"{label}: złożony, {run_dir.name}", flush=True)
            elif run_dir is None:
                print(f"{label}: start", flush=True)
                run_dir, summary = train_run(run.config, experiment, run.variant,
                                             root=args.out, device=device)
                counts["wytrenowane"] += 1
                print(f"{label}: val_acc {summary['val_acc']:.4f}, "
                      f"{summary['train_time_s']:.0f} s, {run_dir.name}", flush=True)
            for split, file in missing:
                result = evaluate_run(run_dir, split, device, split_file=file, plots=False)
                counts["ocenione"] += 1
                print(f"{label}: {result['split']} accuracy {result['accuracy']:.4f}", flush=True)
        except Exception:
            # jeden nieudany wariant nie zatrzymuje siatki zostawionej na noc
            log.exception("%s: przebieg nieudany", label)
            counts["błędy"] += 1
            failed.append(f"{run.variant} s{run.seed}")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"{experiment}: " + ", ".join(f"{k} {v}" for k, v in counts.items() if v))
    if failed:
        print("Nieudane: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
