"""Tabele wyników na własnych zdjęciach według sesji, z zapisanych już predykcji (F7-T10).

    python scripts/report_own.py --classifier experiments/<przebieg>/metrics/predictions_own_test.csv
    python scripts/report_own.py --pipeline experiments/<przebieg>/test/cards.csv

Przy każdej dokładności podany jest 95% przedział ufności (Wilson).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from cardvision.evaluation.own_report import classifier_table, format_share, pipeline_table

CROPS = Path(__file__).resolve().parents[1] / "data" / "metadata" / "crops.csv"


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--classifier", type=Path, nargs="*", default=[])
    parser.add_argument("--pipeline", type=Path, nargs="*", default=[])
    args = parser.parse_args(argv)

    for path in args.classifier:
        print(f"\n{path.stem}\n\n| sesja | poprawne |\n|---|---|")
        for session, r in classifier_table(pd.read_csv(path)).iterrows():
            print(f"| {session} | {format_share(r.correct, r.n)} |")
    crops = pd.read_csv(CROPS)
    for path in args.pipeline:
        print(f"\npotok: {path.parent.name}\n\n| karty | sesja | znalezione | poprawne ze wszystkich "
              "| wyprostowane | fałszywe |\n|---|---|---|---|---|---|")
        for (covered, session), r in pipeline_table(pd.read_csv(path), crops).iterrows():
            print(f"| {'zasłonięte' if covered else 'całe'} | {session} | {r.found}/{r.n} "
                  f"| {format_share(r.correct, r.n)} | {r.rectified}/{r.found} "
                  f"| {'—' if covered else r['false']} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
