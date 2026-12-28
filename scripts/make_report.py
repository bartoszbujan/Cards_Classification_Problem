"""Tabela i wykresy eksperymentu z zapisanych przebiegów (F9-T2).

Zapisuje ``experiments/<eksperyment>/tables`` i ``plots``; przy każdym pliku powstaje lista
przebiegów i commitów, z których pochodzą liczby. Braki kończą się błędem.

    python scripts/make_report.py --config configs/experiments/e00_smoke.yaml \\
        --root data/interim/runs
    python scripts/make_report.py --config ... --partial   # z tego, co już jest
"""

from __future__ import annotations

import argparse
from pathlib import Path

from cardvision.evaluation.report import (
    collect,
    report_section,
    required_metrics,
    write_report,
)
from cardvision.utils.experiment import REPO_ROOT
from cardvision.utils.grid import load_definition


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="definicja eksperymentu")
    parser.add_argument("--root", type=Path, default=REPO_ROOT / "experiments",
                        help="katalog nadrzędny przebiegów; domyślnie experiments/")
    parser.add_argument("--partial", action="store_true",
                        help="raport mimo braków, z dopiskiem w nazwach plików")
    args = parser.parse_args(argv)

    definition = load_definition(args.config)
    collected = collect(definition, required_metrics(*report_section(definition)), args.root)
    if collected.missing:
        print("Braki:")
        for item in collected.missing:
            print(f"  {item}")
        if not args.partial or collected.runs.empty:
            print("Raport nie powstał. Treningi i oceny uzupełnia run_experiment.py, "
                  "czasy inferencji benchmark_classifier.py.")
            return 1
    dirty = [s["run"] for s in collected.sources if s["dirty"]]
    if dirty:
        print("Uwaga, przebiegi z niezatwierdzonymi zmianami w kodzie: " + ", ".join(dirty))
    for path in write_report(definition, collected, args.root / definition["experiment"]):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
