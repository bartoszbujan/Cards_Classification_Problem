"""Podzbiór zbioru treningowego przy niezmienionych val i test (F9-T4, E2).

Podzbiór jest losowany osobno w każdej klasie, całymi grupami kopii. Jeden plik służy
wszystkim ziarnom, więc rozrzut wyników nie obejmuje doboru obrazów.

    python scripts/build_train_subset.py --fraction 0.25
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from build_splits import write_split

from cardvision.datasets.splitting import SPLIT_NAMES, train_subset

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SPLIT = REPO_ROOT / "data" / "splits" / "classification_v1.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    source = json.loads(args.split_file.read_text(encoding="utf-8"))
    splits = {**source["splits"], "train": train_subset(source["splits"]["train"],
                                                        args.fraction, args.seed)}
    per_class = Counter(e["label"] for e in splits["train"])
    header = {
        "dataset": source["dataset"],
        "version": f"{source['version']}_train{round(args.fraction * 100)}",
        "root": source["root"],
        "source": args.split_file.name,
        "seed": args.seed,
        "train_fraction": args.fraction,
        "images": {s: len(splits[s]) for s in SPLIT_NAMES},
        "groups": {s: len({e["group"] for e in splits[s]}) for s in SPLIT_NAMES},
        "train_images_per_class": {"min": min(per_class.values()), "max": max(per_class.values())},
    }
    entries = [e for s in SPLIT_NAMES for e in splits[s]]
    split_of = [s for s in SPLIT_NAMES for _ in splits[s]]
    path = args.split_file.with_name(f"{source['dataset']}_{header['version']}.json")
    write_split(path, header, entries, split_of)
    print(f"{path.name}: {header['images']}, klas w train {len(per_class)}, "
          f"na klasę {header['train_images_per_class']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
