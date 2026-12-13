"""Weryfikacja rozłączności podziałów train / val / test (F2-T8).

Sprawdzenie jest niezależne od numerów grup zapisanych w pliku podziału: hashe,
MD5 i odległości pikselowe liczone są od nowa z obrazów. Wynik trafia do
``data/splits/<zbiór>_<wersja>_verification.md``; kod wyjścia 1 oznacza przeciek.

    python scripts/verify_splits.py classification
    python scripts/verify_splits.py detection
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from cardvision.datasets import checks
from cardvision.datasets.duplicates import candidate_pairs, rule_pairs, verify_candidates
from cardvision.datasets.splitting import SPLIT_NAMES

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "data" / "splits.yaml"
CROSS_KEYS = checks.split_pairs(SPLIT_NAMES)


def load_yaml(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_split(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    files, split_of, label_of = [], [], []
    for name in SPLIT_NAMES:
        for e in data["splits"][name]:
            files.append(e["file"])
            split_of.append(name)
            # obraz detekcyjny porównywany jest po zbiorze klas, tak jak w audycie
            label_of.append(e["label"] if "label" in e else ",".join(e["classes"]))
    return data, files, split_of, label_of


def judged_distinct(dataset: str) -> set[frozenset[str]]:
    """Pary ocenione ręcznie w F2-T5 jako różne zdjęcia (same_image = 0)."""
    path = REPO_ROOT / "data" / "metadata" / "audit_review" / dataset / "review_pairs.csv"
    with path.open(encoding="utf-8-sig", newline="") as f:
        return {frozenset((r["file_a"], r["file_b"]))
                for r in csv.DictReader(f, delimiter=";") if r["same_image"].strip() == "0"}


def cross(pairs, split_of):
    return [p for p in pairs if split_of[p[0]] != split_of[p[1]]]


def by_split_pair(pairs, split_of) -> dict[str, int]:
    counts = Counter(checks.pair_split_key(split_of[i], split_of[j], SPLIT_NAMES)
                     for i, j, *_ in pairs)
    return {k: counts.get(k, 0) for k in CROSS_KEYS}


def verify(dataset: str, cfg: dict, audit: dict) -> tuple[dict, list[str]]:
    dup = audit["duplicates"]
    path = REPO_ROOT / cfg["output_dir"] / f"{dataset}_{cfg['version']}.json"
    data, files, split_of, label_of = load_split(path)
    root = REPO_ROOT / data["root"]

    repeated = [f for f, n in Counter(files).items() if n > 1]
    missing = [f for f in files if not (root / f).is_file()]

    print(f"Skanowanie {len(files)} obrazów (MD5, pHash)", flush=True)
    infos = [checks.scan_image(root / f, audit["hash_size"]) for f in files]
    md5_cross = [g for g in checks.exact_duplicates(infos)
                 if len({split_of[i] for i in g}) > 1]

    candidates = candidate_pairs(infos, dup["phash_max_distance"])
    # do porównania pikselowego wystarczą pary z różnych podziałów
    candidates = {k: cross(v, split_of) for k, v in candidates.items()}
    verified = verify_candidates(root, files, candidates, dup["pixel_size"],
                                 dup["pixel_percentile"])
    rule = rule_pairs(verified, label_of, dup["group_pixel_max"], dup["group_phash_max"])
    distinct = judged_distinct(dataset)
    reviewed = [p for p in rule if frozenset((files[p[0]], files[p[1]])) in distinct]
    leaks = [p for p in rule if frozenset((files[p[0]], files[p[1]])) not in distinct]

    phash_info = {}
    for t in dup["phash_thresholds"]:
        sel = [p for p in candidates["orig"] if p[2] <= t]
        phash_info[str(t)] = {
            "pairs": len(sel),
            "same_label": sum(label_of[i] == label_of[j] for i, j, _ in sel),
        }
    pixel_info = {}
    all_verified = verified["orig"] + verified["flip"]
    for t in dup["pixel_thresholds"] + [dup["group_pixel_max"]]:
        sel = [p for p in all_verified if p[3] <= t]
        pixel_info[str(t)] = {
            "pairs": len(sel),
            "same_label": sum(label_of[i] == label_of[j] for i, j, *_ in sel),
        }

    result = {
        "dataset": dataset,
        "split_file": path.relative_to(REPO_ROOT).as_posix(),
        "images": dict(Counter(split_of)),
        "repeated_files": repeated,
        "missing_files": missing,
        "md5_cross_groups": [[files[i] for i in g] for g in md5_cross],
        "rule_cross_pairs": by_split_pair(rule, split_of),
        "rule_cross_judged_distinct": [
            {"file_a": files[i], "file_b": files[j], "pixel_distance": round(pix, 1)}
            for i, j, pix in reviewed],
        "leaks": [
            {"file_a": files[i], "file_b": files[j], "split_a": split_of[i],
             "split_b": split_of[j], "pixel_distance": round(pix, 1)}
            for i, j, pix in leaks],
        "phash_cross": phash_info,
        "pixel_cross": pixel_info,
    }

    if dataset == "detection":
        sessions = checks.capture_sessions(files, audit["detection"]["session_gap_s"])
        members = defaultdict(set)
        for s, sp in zip(sessions, split_of):
            if s is not None:
                members[s].add(sp)
        result["sessions_across_splits"] = sum(len(v) > 1 for v in members.values())
        result["sessions_per_split"] = {
            name: sum(name in v for v in members.values()) for name in SPLIT_NAMES}

    failures = []
    if repeated:
        failures.append(f"pliki w więcej niż jednym podziale: {len(repeated)}")
    if missing:
        failures.append(f"brakujące pliki: {len(missing)}")
    if md5_cross:
        failures.append(f"identyczne pliki (MD5) w różnych podziałach: {len(md5_cross)}")
    if leaks:
        failures.append(f"kopie w różnych podziałach: {len(leaks)}")
    if result.get("sessions_across_splits"):
        failures.append(f"serie zdjęć w kilku podziałach: {result['sessions_across_splits']}")
    return result, failures


def write_markdown(path: Path, r: dict, failures: list[str], audit: dict) -> None:
    dup = audit["duplicates"]
    lines = [
        f"# Weryfikacja rozłączności: {r['dataset']}",
        "",
        f"- Plik podziału: `{r['split_file']}`",
        f"- Obrazy: {', '.join(f'{k}: {v}' for k, v in r['images'].items())}",
        f"- Wynik: **{'PRZECIEK — ' + '; '.join(failures) if failures else 'brak przecieku'}**",
        "",
        "## Kontrole twarde (wymagane zero)",
        "",
        "| kontrola | wynik |",
        "|---|---|",
        f"| plik w więcej niż jednym podziale | {len(r['repeated_files'])} |",
        f"| plik z listy nieobecny na dysku | {len(r['missing_files'])} |",
        f"| identyczne pliki (MD5) w różnych podziałach | {len(r['md5_cross_groups'])} |",
        f"| kopie wg reguły roboczej w różnych podziałach, bez ręcznej oceny „różne” "
        f"| {len(r['leaks'])} |",
    ]
    if "sessions_across_splits" in r:
        lines.append(f"| serie zdjęć w więcej niż jednym podziale "
                     f"| {r['sessions_across_splits']} |")
        lines += ["", "Serie w podziałach: "
                  + ", ".join(f"{k}: {v}" for k, v in r["sessions_per_split"].items()) + "."]
    lines += [
        "",
        f"Reguła robocza (F2-T5, F2-T8): ta sama etykieta i (pHash ≤ {dup['group_phash_max']} "
        f"albo pHash ≤ {dup['phash_max_distance']} i odległość pikselowa "
        f"≤ {dup['group_pixel_max']}), także przez odbicie lustrzane. "
        "Pary między podziałami wg tej reguły: "
        + ", ".join(f"{k}: {v}" for k, v in r["rule_cross_pairs"].items()) + ".",
        "",
    ]
    if r["rule_cross_judged_distinct"]:
        lines += ["Pary spełniające regułę, ocenione ręcznie w F2-T5 jako różne zdjęcia "
                  "(te same karty, inne ujęcie):", ""]
        lines += [f"- `{p['file_a']}` — `{p['file_b']}` (odległość {p['pixel_distance']})"
                  for p in r["rule_cross_judged_distinct"]]
        lines.append("")
    if r["leaks"]:
        lines += ["Przecieki:", ""]
        lines += [f"- {p['split_a']} `{p['file_a']}` — {p['split_b']} `{p['file_b']}` "
                  f"(odległość {p['pixel_distance']})" for p in r["leaks"]]
        lines.append("")
    lines += [
        "## Pary podobne między podziałami (informacyjnie)",
        "",
        "Sam pHash łączy różne karty jednej talii, dlatego pary o różnych etykietach nie są",
        "przeciekiem — to różne karty o podobnym wyglądzie całego obrazu.",
        "",
        "| pHash ≤ | pary | ta sama etykieta | różne etykiety |",
        "|---|---|---|---|",
    ]
    for t, v in r["phash_cross"].items():
        lines.append(f"| {t} | {v['pairs']} | {v['same_label']} | {v['pairs'] - v['same_label']} |")
    lines += ["", "| odległość pikselowa ≤ | pary | ta sama etykieta | różne etykiety |",
              "|---|---|---|---|"]
    for t, v in r["pixel_cross"].items():
        lines.append(f"| {t} | {v['pairs']} | {v['same_label']} | {v['pairs'] - v['same_label']} |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", choices=["classification", "detection"])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args(argv)

    cfg = load_yaml(args.config)
    audit = load_yaml(REPO_ROOT / cfg["audit_config"])
    result, failures = verify(args.dataset, cfg, audit)

    out = REPO_ROOT / cfg["output_dir"] / f"{args.dataset}_{cfg['version']}_verification.md"
    write_markdown(out, result, failures, audit)
    print(out.read_text(encoding="utf-8"))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
