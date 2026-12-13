"""Budowa podziałów train / val / test bez przecieku między nimi (F2-T7).

Podział jest rozłączny na poziomie grupy, a nie pliku: kopie jednego obrazu (zbiór
klasyfikacyjny) i serie zdjęć (zbiór detekcyjny) trafiają w całości do jednego podziału.
Wynik to listy plików w ``data/splits/<zbiór>_<wersja>.json``.

    python scripts/build_splits.py classification
    python scripts/build_splits.py detection
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

from cardvision import labels
from cardvision.datasets import checks
from cardvision.datasets.duplicates import candidate_pairs, duplicate_groups, verify_candidates
from cardvision.datasets.index import (
    apply_exclusions,
    index_classification,
    index_detection,
    load_exclusions,
)
from cardvision.datasets.splitting import (
    SPLIT_NAMES,
    covers_all,
    search_group_split,
    stratified_group_split,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "data" / "splits.yaml"


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_records(dataset: str, audit: dict):
    root = REPO_ROOT / audit["datasets"][dataset]["root"]
    if dataset == "classification":
        records = index_classification(root)
    else:
        records, _ = index_detection(root)
    excluded = load_exclusions(REPO_ROOT / audit["exclusions"], dataset)
    return root, apply_exclusions(records, excluded), len(excluded)


def classification_split(root: Path, records, audit: dict, cfg: dict):
    dup = audit["duplicates"]
    mapping, nonstandard = checks.map_labels(r.label for r in records)
    if nonstandard:
        raise ValueError(f"Klasy spoza standardu po wykluczeniach: {nonstandard}")
    card_of = [mapping[r.label] for r in records]

    print(f"Skanowanie {len(records)} obrazów (pHash)", flush=True)
    infos = [checks.scan_image(root / r.rel, audit["hash_size"]) for r in records]
    broken = [r.rel for r, info in zip(records, infos) if info.error]
    if broken:
        raise ValueError(f"Uszkodzone pliki spoza listy wykluczeń: {broken[:5]}")
    candidates = candidate_pairs(infos, dup["phash_max_distance"])
    verified = verify_candidates(root, [r.rel for r in records], candidates,
                                 dup["pixel_size"], dup["pixel_percentile"])
    groups = duplicate_groups(len(records), verified, card_of, dup["group_pixel_max"],
                              dup["group_phash_max"]).tolist()

    split_of = stratified_group_split(groups, card_of, cfg["ratios"], cfg["seed"])
    entries = [{"file": r.rel, "label": c, "group": g}
               for r, c, g in zip(records, card_of, groups)]
    per_class = {s: Counter(c for c, sp in zip(card_of, split_of) if sp == s)
                 for s in SPLIT_NAMES}
    summary = {
        "grouping": (f"kopie: ta sama etykieta i (pHash <= {dup['group_phash_max']} albo "
                     f"pHash <= {dup['phash_max_distance']} i odległość pikselowa "
                     f"<= {dup['group_pixel_max']}), także przez odbicie"),
        "images_per_class": {s: {"min": min(per_class[s][c] for c in labels.CARDS),
                                 "max": max(per_class[s][c] for c in labels.CARDS)}
                             for s in SPLIT_NAMES},
        "missing_classes": covers_all(split_of, [{c} for c in card_of], set(labels.CARDS)),
    }
    return entries, groups, split_of, summary


def detection_split(root: Path, records, audit: dict, cfg: dict):
    det = cfg["detection"]
    with (root / "data.yaml").open(encoding="utf-8") as f:
        class_names = yaml.safe_load(f)["names"]
    mapping, nonstandard = checks.map_labels(class_names)
    if nonstandard:
        raise ValueError(f"Klasy spoza standardu: {nonstandard}")
    classes_of = [{mapping[class_names[b.cls]] for b in r.boxes} for r in records]

    sessions = checks.capture_sessions([r.rel for r in records],
                                       audit["detection"]["session_gap_s"])
    # plik bez znacznika czasu tworzy własną grupę (numery za ostatnią serią)
    next_id = max((s for s in sessions if s is not None), default=-1) + 1
    groups = []
    for s in sessions:
        if s is None:
            s, next_id = next_id, next_id + 1
        groups.append(s)

    required = set(labels.CARDS) if det["require_all_classes"] else set()
    split_of, attempt = search_group_split(
        groups, classes_of, required, cfg["ratios"], cfg["seed"],
        det["max_attempts"], det["tolerance"])
    entries = [{"file": r.rel, "classes": sorted(c), "group": g}
               for r, c, g in zip(records, classes_of, groups)]
    boxes = {s: sum(len(r.boxes) for r, sp in zip(records, split_of) if sp == s)
             for s in SPLIT_NAMES}
    summary = {
        "grouping": f"serie zdjęć: odstęp <= {audit['detection']['session_gap_s']} s",
        "attempt": attempt,
        "boxes": boxes,
        "require_all_classes": det["require_all_classes"],
        "missing_classes": covers_all(split_of, classes_of, set(labels.CARDS)),
    }
    return entries, groups, split_of, summary


def check_disjoint(groups: list[int], split_of: list[str]) -> None:
    """Żadna grupa nie może leżeć w dwóch podziałach - inaczej podział ma przeciek."""
    seen: dict[int, str] = {}
    for g, s in zip(groups, split_of):
        if seen.setdefault(g, s) != s:
            raise AssertionError(f"Grupa {g} w podziałach {seen[g]} i {s}")


def plot_classes(path: Path, entries, split_of, unit: str) -> None:
    """Liczność klas w każdym podziale - wykres do opisu zbioru w pracy (F2-T9)."""
    fig, axes = plt.subplots(len(SPLIT_NAMES), 1, figsize=(14, 2.6 * len(SPLIT_NAMES)))
    for ax, name in zip(axes, SPLIT_NAMES):
        counts = Counter()
        for e, s in zip(entries, split_of):
            if s == name:
                counts.update(e["classes"] if "classes" in e else [e["label"]])
        values = [counts[c] for c in labels.CARDS]
        ax.bar(range(len(values)), values, color="#4c72b0")
        ax.set_xticks(range(len(values)), labels.CARDS, rotation=90, fontsize=7)
        ax.set_ylabel(unit)
        ax.set_title(f"{name}: {sum(s == name for s in split_of)} obrazów, "
                     f"na klasę min {min(values)}, max {max(values)}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_split(path: Path, header: dict, entries, split_of) -> None:
    """JSON z jednym plikiem na wiersz - czytelny w diffie przy zmianie podziału."""
    lines = ["{"]
    for key, value in header.items():
        lines.append(f"  {json.dumps(key)}: {json.dumps(value, ensure_ascii=False)},")
    lines.append('  "splits": {')
    for n, name in enumerate(SPLIT_NAMES):
        chosen = sorted((e for e, s in zip(entries, split_of) if s == name),
                        key=lambda e: e["file"])
        rows = [f"    {json.dumps(e, ensure_ascii=False)}" for e in chosen]
        lines.append(f"    {json.dumps(name)}: [")
        lines.append(",\n".join(rows))
        lines.append("    ]" + ("," if n < len(SPLIT_NAMES) - 1 else ""))
    lines += ["  }", "}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


SPLITTERS = {"classification": classification_split, "detection": detection_split}


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", choices=sorted(SPLITTERS))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    audit = load_yaml(REPO_ROOT / cfg["audit_config"])
    if set(cfg["ratios"]) != set(SPLIT_NAMES) or abs(sum(cfg["ratios"].values()) - 1) > 1e-9:
        raise ValueError(f"ratios: oczekiwane {SPLIT_NAMES} sumujące się do 1")

    root, records, n_excluded = load_records(args.dataset, audit)
    entries, groups, split_of, summary = SPLITTERS[args.dataset](root, records, audit, cfg)
    check_disjoint(groups, split_of)

    counts = Counter(split_of)
    group_counts = {s: len({g for g, sp in zip(groups, split_of) if sp == s})
                    for s in SPLIT_NAMES}
    header = {
        "dataset": args.dataset,
        "version": cfg["version"],
        "root": audit["datasets"][args.dataset]["root"],
        "seed": cfg["seed"],
        "ratios": cfg["ratios"],
        "excluded_files": n_excluded,
        "images": {s: counts[s] for s in SPLIT_NAMES},
        "shares": {s: round(counts[s] / len(split_of), 4) for s in SPLIT_NAMES},
        "groups": group_counts,
    } | summary

    out = REPO_ROOT / cfg["output_dir"] / f"{args.dataset}_{cfg['version']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    write_split(out, header, entries, split_of)
    figure = REPO_ROOT / cfg["figure_dir"] / f"{args.dataset}_{cfg['version']}_classes.png"
    figure.parent.mkdir(parents=True, exist_ok=True)
    unit = "obrazy" if args.dataset == "classification" else "obrazy z daną kartą"
    plot_classes(figure, entries, split_of, unit)
    print(json.dumps(header, ensure_ascii=False, indent=2))
    print(f"Zapisano {out.relative_to(REPO_ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
