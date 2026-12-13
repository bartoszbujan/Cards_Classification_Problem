"""Audyt zbioru danych przed treningiem (sekcja 5.3 planu, F2-T4).

Liczy kontrole z sekcji 5.3 i zapisuje raport, listę par podobnych obrazów, wykresy
oraz siatki do ręcznego przeglądu w ``data/interim/audit/<zbiór>/``. Dane w
``data/raw/`` pozostają nietknięte.

Duplikaty wykrywane są dwuetapowo: pHash wybiera kandydatów, a porównanie pikselowe
w kolorze rozstrzyga, czy to ten sam obraz (opis w ``cardvision.datasets.similarity``).

    python scripts/audit_dataset.py classification
    python scripts/audit_dataset.py detection
    python scripts/audit_dataset.py classification --clean   # po wykluczeniach (F2-T6)

Z ``--clean`` pliki z ``data/metadata/exclusions.csv`` są pomijane, a wyniki trafiają do
``data/interim/audit/<zbiór>_clean/``, żeby nie nadpisać audytu surowego zbioru.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Rectangle
from PIL import Image

from cardvision import labels
from cardvision.datasets import checks
from cardvision.datasets.hashing import find_pairs
from cardvision.datasets.index import (
    SPLITS,
    ImageRecord,
    index_classification,
    apply_exclusions,
    index_detection,
    load_exclusions,
)
from cardvision.datasets.similarity import load_thumbnail, verify_pairs

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "data" / "audit.yaml"
SPLIT_KEYS = [*SPLITS, *checks.split_pairs(SPLITS)]


def load_config(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def scan_all(root: Path, records, hash_size: int) -> list[checks.ImageInfo]:
    infos = []
    for n, r in enumerate(records, 1):
        infos.append(checks.scan_image(root / r.rel, hash_size))
        if n % 1000 == 0 or n == len(records):
            print(f"  przeskanowano {n}/{len(records)}", flush=True)
    return infos


# --- duplikaty -------------------------------------------------------------------------

def candidate_pairs(infos, max_distance: int) -> dict[str, list[tuple[int, int, int]]]:
    """Kandydaci z pHash: oryginał-oryginał oraz oryginał-odbicie (bez par już znalezionych)."""
    valid = [i for i, info in enumerate(infos) if info.error is None]

    def remap(pairs):
        return [(valid[i], valid[j], d) for i, j, d in pairs]

    orig = [infos[i].hashes["orig"] for i in valid]
    flip = [infos[i].hashes["flip"] for i in valid]
    plain = remap(find_pairs(orig, max_distance=max_distance))
    known = {(i, j) for i, j, _ in plain}
    best: dict[tuple[int, int], int] = {}
    for i, j, d in remap(find_pairs(orig, flip, max_distance=max_distance)):
        key = (min(i, j), max(i, j))
        if key not in known:
            best[key] = min(d, best.get(key, d))
    return {"orig": plain, "flip": [(i, j, d) for (i, j), d in sorted(best.items())]}


def verify_candidates(root: Path, records, candidates, size: int, percentile: float):
    """Odległość pikselowa dla każdej pary kandydatów: krotki (i, j, pHash, piksele)."""
    needed = sorted({k for pairs in candidates.values() for i, j, _ in pairs for k in (i, j)})
    print(f"Porównanie pikselowe: {sum(map(len, candidates.values()))} par, "
          f"{len(needed)} obrazów")
    thumbs = {k: load_thumbnail(root / records[k].rel, size) for k in needed}
    return {
        "orig": verify_pairs(candidates["orig"], thumbs, percentile),
        "flip": verify_pairs(candidates["flip"], thumbs, percentile, mirror=True),
    }


def label_conflicts(pairs, label_of, threshold: float) -> int:
    """Pary podobnych obrazów z różnymi etykietami - błąd etykiety albo fałszywe dopasowanie."""
    return sum(1 for i, j, d in pairs if d <= threshold and label_of[i] != label_of[j])


def duplicate_analysis(root: Path, records, infos, label_of, title_of, cfg: dict,
                       out_dir: Path, rng: random.Random) -> dict:
    """Duplikaty dokładne i dwuetapowe wykrywanie prawie identycznych obrazów.

    ``label_of`` służy do porównań (para o różnych etykietach jest podejrzana),
    ``title_of`` - do podpisów na siatkach.
    """
    dup = cfg["duplicates"]
    splits = [r.split for r in records]
    print("Szukanie kandydatów na duplikaty (pHash)")
    candidates = candidate_pairs(infos, dup["phash_max_distance"])
    verified = verify_candidates(root, records, candidates, dup["pixel_size"],
                                 dup["pixel_percentile"])
    orig_pix = [(i, j, pix) for i, j, _, pix in verified["orig"]]
    # reguła robocza z F2-T5: odbicie lustrzane też jest kopią, a różna etykieta
    # w ocenionej próbce zawsze oznaczała różne karty
    same_label = [(i, j, pix) for pairs in verified.values() for i, j, _, pix in pairs
                  if label_of[i] == label_of[j]]
    exact = checks.exact_duplicates(infos)

    write_pairs_csv(out_dir / "duplicates.csv", verified, exact, records, title_of)
    plot_pixel_distance_hist(out_dir / "pixel_distance_hist.png", verified, label_of)
    chosen = select_review_pairs(verified, dup, rng)
    plot_review_grid(out_dir / "review_pairs.png", root, records, title_of, chosen)
    write_review_csv(out_dir / "review_pairs.csv", chosen, records, title_of)

    return {
        "exact_duplicates": {
            "groups": len(exact),
            "files": sum(len(g) for g in exact),
            "cross_split_groups": sum(len({splits[i] for i in g}) > 1 for g in exact),
            "label_conflict_groups": sum(len({label_of[i] for i in g}) > 1 for g in exact),
        },
        "candidates": {
            "max_distance": dup["phash_max_distance"],
            "orig": len(candidates["orig"]),
            "flip": len(candidates["flip"]),
        },
        "phash_only": checks.near_duplicate_stats(
            candidates["orig"], splits, dup["phash_thresholds"], SPLITS),
        "phash_label_conflicts": {str(t): label_conflicts(candidates["orig"], label_of, t)
                                  for t in dup["phash_thresholds"]},
        "near_duplicates": checks.near_duplicate_stats(
            orig_pix, splits, dup["pixel_thresholds"], SPLITS),
        "label_conflicts": {str(t): label_conflicts(orig_pix, label_of, t)
                            for t in dup["pixel_thresholds"]},
        "mirrored": {str(t): sum(1 for p in verified["flip"] if p[3] <= t)
                     for t in dup["pixel_thresholds"]},
        "duplicate_groups": checks.near_duplicate_stats(
            same_label, splits, [dup["group_pixel_max"]], SPLITS),
    }


def write_pairs_csv(path: Path, verified, exact_groups, records, title_of) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["kind", "phash_distance", "pixel_distance", "split_a", "split_b",
                    "label_a", "label_b", "file_a", "file_b"])
        for group in exact_groups:
            first = group[0]
            for other in group[1:]:
                a, b = records[first], records[other]
                w.writerow(["md5", 0, 0.0, a.split, b.split, title_of[first], title_of[other],
                            a.rel, b.rel])
        for kind, pairs in verified.items():
            for i, j, hd, pix in sorted(pairs, key=lambda p: (p[3], p[0], p[1])):
                a, b = records[i], records[j]
                w.writerow([kind, hd, f"{pix:.1f}", a.split, b.split, title_of[i], title_of[j],
                            a.rel, b.rel])


def select_review_pairs(verified, dup: dict, rng: random.Random):
    """Pary do ręcznej oceny, losowane równomiernie z przedziałów odległości pikselowej."""
    pairs = [("orig", *p) for p in verified["orig"]] + [("flip", *p) for p in verified["flip"]]
    edges = np.linspace(0, dup["review_max"], dup["review_bins"] + 1)
    chosen = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        in_bin = [p for p in pairs if lo <= p[4] < hi]
        chosen += rng.sample(in_bin, min(dup["review_pairs_per_bin"], len(in_bin)))
    return sorted(chosen, key=lambda p: p[4])


def open_review_csv(path: Path):
    """Plik CSV do ręcznego wypełnienia w Excelu.

    Polski Excel rozdziela kolumny średnikiem i rozpoznaje UTF-8 dopiero po znaczniku BOM,
    dlatego te pliki (w odróżnieniu od pozostałych wyników) zapisuję w tym formacie.
    """
    f = path.open("w", encoding="utf-8-sig", newline="")
    return f, csv.writer(f, delimiter=";")


def write_review_csv(path: Path, chosen, records, title_of) -> None:
    f, w = open_review_csv(path)
    with f:
        w.writerow(["nr", "kind", "phash_distance", "pixel_distance", "label_a", "label_b",
                    "file_a", "file_b", "same_image", "comment"])
        # odległość jako liczba całkowita - Excel zamieniłby "12.5" na datę
        for k, (kind, i, j, hd, pix) in enumerate(chosen, 1):
            w.writerow([k, kind, hd, round(pix), title_of[i], title_of[j],
                        records[i].rel, records[j].rel, "", ""])


# --- wykresy i siatki ----------------------------------------------------------------

def _save(fig, path: Path, dpi: int = 120) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_class_hist(path: Path, counts: dict, unit: str) -> None:
    fig, axes = plt.subplots(len(counts), 1, figsize=(14, 3 * len(counts)), squeeze=False)
    for ax, (split, info) in zip(axes[:, 0], counts.items()):
        values = [info["counts"][c] for c in labels.CARDS]
        ax.bar(range(len(values)), values, color="#4c72b0")
        ax.set_xticks(range(len(values)), labels.CARDS, rotation=90, fontsize=7)
        ax.set_ylabel(f"liczba {unit}")
        ax.set_title(f"{split}: min {info['min']}, max {info['max']}, średnio {info['mean']:.1f}")
    _save(fig, path)


def plot_resolution(path: Path, infos) -> None:
    ok = [i for i in infos if i.error is None]
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter([i.width for i in ok], [i.height for i in ok], s=8, alpha=0.4)
    ax.set_xlabel("szerokość [px]")
    ax.set_ylabel("wysokość [px]")
    ax.set_title(f"Rozdzielczość obrazów (n = {len(ok)})")
    _save(fig, path)


def plot_pixel_distance_hist(path: Path, verified, label_of) -> None:
    """Rozkład odległości pikselowej osobno dla par o tej samej i różnej etykiecie."""
    same = [pix for i, j, _, pix in verified["orig"] if label_of[i] == label_of[j]]
    diff = [pix for i, j, _, pix in verified["orig"] if label_of[i] != label_of[j]]
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.arange(0, 256, 5)
    ax.hist(same, bins=bins, alpha=0.6, label=f"ta sama etykieta (n = {len(same)})")
    ax.hist(diff, bins=bins, alpha=0.6, label=f"różne etykiety (n = {len(diff)})")
    ax.set_xlabel("odległość pikselowa (percentyl różnicy, 0-255)")
    ax.set_ylabel("liczba par kandydatów")
    ax.set_yscale("log")
    ax.legend()
    _save(fig, path)


def _show(ax, root: Path, record, mirror: bool = False, boxes: bool = False) -> None:
    with Image.open(root / record.rel) as img:
        img = img.convert("RGB")
        if mirror:
            img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        ax.imshow(img)
        if boxes:
            for b in record.boxes:
                x0, y0 = (b.cx - b.w / 2) * img.width, (b.cy - b.h / 2) * img.height
                ax.add_patch(Rectangle((x0, y0), b.w * img.width, b.h * img.height,
                                       fill=False, color="lime", linewidth=0.8))


def plot_sample_grid(path: Path, root: Path, records, title_of, indices,
                     boxes: bool = False, cols: int = 10) -> None:
    rows = (len(indices) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 1.9), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (n, idx) in zip(axes.flat, enumerate(indices, 1)):
        _show(ax, root, records[idx], boxes=boxes)
        ax.set_title(f"{n}. {title_of[idx]}", fontsize=8)
    _save(fig, path, dpi=110)


def write_sample_csv(path: Path, records, title_of, indices) -> None:
    f, w = open_review_csv(path)
    with f:
        w.writerow(["nr", "file", "split", "label", "label_ok", "comment"])
        for n, idx in enumerate(indices, 1):
            w.writerow([n, records[idx].rel, records[idx].split, title_of[idx], "", ""])


def plot_review_grid(path: Path, root: Path, records, title_of, chosen) -> None:
    cols = 4  # dwie pary w wierszu
    rows = max(1, (len(chosen) + 1) // 2)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.9, rows * 2.1), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for k, (kind, i, j, hd, pix) in enumerate(chosen):
        for col, idx in enumerate((i, j)):
            ax = axes[k // 2, (k % 2) * 2 + col]
            _show(ax, root, records[idx], mirror=(col == 1 and kind == "flip"))
            head = f"#{k + 1} p={pix:.0f}" if col == 0 else f"{kind} h={hd}"
            ax.set_title(f"{head}\n{records[idx].split} {title_of[idx]}", fontsize=7)
    _save(fig, path, dpi=110)


def plot_box_stats(path: Path, box_report: dict) -> None:
    per_image = box_report["boxes_per_image"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.bar(list(per_image), list(per_image.values()), color="#4c72b0")
    ax1.set_xlabel("liczba ramek na obrazie")
    ax1.set_ylabel("liczba obrazów")
    ax2.hist(box_report["aspect_values"], bins=40, color="#dd8452")
    for ratio, name in ((88 / 63, "poker"), (89 / 57, "bridge")):
        ax2.axvline(ratio, color="k", linestyle="--", linewidth=0.8)
        ax2.text(ratio, ax2.get_ylim()[1] * 0.95, f" {name}", fontsize=8)
    ax2.set_xlabel("proporcja ramki wysokość/szerokość [px]")
    ax2.set_ylabel("liczba ramek")
    _save(fig, path)


# --- raport --------------------------------------------------------------------------

def stats_table(title: str, stats: dict, conflicts: dict, extra: dict | None = None):
    header = ("| próg | pary | " + " | ".join(SPLIT_KEYS)
              + " | obrazy w parach | grupy ≥ 2 | największa grupa | różne etykiety |"
              + (" odbicie |" if extra else ""))
    lines = [title, "", header,
             "|---|---|" + "---|" * len(SPLIT_KEYS) + "---|---|---|---|" + ("---|" if extra else "")]
    for t, info in stats.items():
        by = info["pairs_by_split"]
        row = (f"| {t} | {info['pairs']} | " + " | ".join(str(by.get(k, 0)) for k in SPLIT_KEYS)
               + f" | {info['images_in_pairs']} | {info['groups_with_2plus']}"
               + f" | {info['largest_group']} | {conflicts[t]} |")
        if extra:
            row += f" {extra[t]} |"
        lines.append(row)
    return lines + [""]


def write_markdown(path: Path, report: dict) -> None:
    s = report["sizes"]
    lines = [
        f"# Audyt: {report['dataset']}",
        "",
        f"- Katalog: `{report['root']}`",
        f"- Obrazy: {report['images']} ({', '.join(f'{k}: {v}' for k, v in report['images_by_split'].items())})",
        f"- Uszkodzone: {s['corrupt']}; poniżej {report['config']['min_side_px']} px: {s['below_min_side']}",
        f"- Rozdzielczości: {', '.join(f'{k}: {v}' for k, v in list(s['sizes'].items())[:5])}",
        f"- Tryby kolorów: {s['modes']}",
        f"- Etykiety spoza standardu: {report['nonstandard_labels'] or 'brak'}",
        f"- Wykluczone (exclusions.csv): {report.get('excluded') or 'brak'}",
        "",
        f"## Liczność klas ({report['class_unit']})",
        "",
        "| podział | min | max | średnio | brakujące klasy |",
        "|---|---|---|---|---|",
    ]
    for split, info in report["class_counts"].items():
        lines.append(f"| {split} | {info['min']} | {info['max']} | {info['mean']:.1f} | "
                     f"{', '.join(info['missing']) or '—'} |")

    csv_info = report.get("csv")
    if csv_info and csv_info.get("present"):
        lines += [
            "",
            "## Zgodność cards.csv",
            "",
            f"- wiersze: {csv_info['rows']}, zdublowane wiersze: {csv_info['duplicate_rows']}",
            f"- w CSV, brak na dysku: {len(csv_info['missing_on_disk'])} {csv_info['missing_on_disk'][:10]}",
            f"- na dysku, brak w CSV: {len(csv_info['missing_in_csv'])} {csv_info['missing_in_csv'][:10]}",
            f"- inna etykieta: {len(csv_info['label_mismatch'])}; inny podział: {len(csv_info['split_mismatch'])}",
        ]

    box = report.get("boxes")
    if box:
        a, ar = box["aspect_h_over_w_px"], box["area_fraction"]
        lines += [
            "",
            "## Anotacje (ramki)",
            "",
            f"- ramki: {box['boxes']}; pliki anotacji bez obrazu: {len(report['orphan_labels'])}",
            f"- ramki na obraz: {box['boxes_per_image']}",
            f"- problemy: {box['problem_counts'] or 'brak'}",
            f"- proporcja ramki wys./szer. [px]: min {a['min']:.2f}, mediana {a['median']:.2f}, "
            f"p5–p95 {a['p5']:.2f}–{a['p95']:.2f}, max {a['max']:.2f} "
            f"(karta poker 1,40; bridge 1,56; ramki są osiowe, więc przy obróconej karcie "
            f"proporcja ramki nie odpowiada proporcji karty)",
            f"- pole ramki / pole obrazu: min {ar['min']:.4f}, mediana {ar['median']:.4f}, "
            f"max {ar['max']:.4f}",
        ]
        ses = report["sessions"]
        lines += [
            "",
            f"## Serie zdjęć (odstęp ≤ {report['config']['session_gap_s']} s)",
            "",
            f"- pliki ze znacznikiem czasu: {ses['with_timestamp']} z {report['images']}",
            f"- serie: {ses['sessions']}; rozmiar min {ses['size_min']}, mediana "
            f"{ses['size_median']:.0f}, max {ses['size_max']}",
            f"- serie rozdzielone między podziały: {ses['sessions_across_splits']} "
            f"({ses['images_in_mixed_sessions']} obrazów): {ses['mixed_split_combinations']}",
            f"- to samo zdjęcie źródłowe wyeksportowane kilka razy: {report['repeated_sources']}",
        ]

    ex, cand = report["exact_duplicates"], report["candidates"]
    lines += [
        "",
        "## Duplikaty",
        "",
        f"Dokładne (MD5): {ex['groups']} grup, {ex['files']} plików; grupy obejmujące różne "
        f"podziały: {ex['cross_split_groups']}; grupy z różnymi etykietami: "
        f"{ex['label_conflict_groups']}.",
        "",
        f"Kandydaci z pHash (odległość Hamminga ≤ {cand['max_distance']}): "
        f"{cand['orig']} par oryginał-oryginał, {cand['flip']} par wyłącznie przez odbicie.",
        "",
    ]
    lines += stats_table(
        "### Etap 1 — sam pHash (próg = odległość Hamminga; tylko orientacyjnie)",
        report["phash_only"], report["phash_label_conflicts"])
    lines += stats_table(
        "### Etap 2 — po potwierdzeniu pikselowym (próg = odległość pikselowa 0-255)",
        report["near_duplicates"], report["label_conflicts"], report["mirrored"])
    lines += stats_table(
        "### Reguła robocza grupowania (ta sama etykieta, oryginał i odbicie)",
        report["duplicate_groups"], {t: 0 for t in report["duplicate_groups"]})
    lines += [
        "## Nazwy plików",
        "",
        "Najczęstsze wzorce (cyfry zastąpione `#`): "
        + ", ".join(f"`{k}`: {v}" for k, v in report["filename_patterns"].items()),
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def exclude(records, cfg: dict, dataset: str, clean: bool):
    """Rekordy po wykluczeniach i liczba wykluczonych plików według powodu."""
    if not clean:
        return records, {}
    excluded = load_exclusions(REPO_ROOT / cfg["exclusions"], dataset)
    print(f"Wykluczenia: {len(excluded)} plików")
    return apply_exclusions(records, excluded), dict(Counter(excluded.values()))


def base_report(name: str, root: Path, cfg: dict, records, infos) -> dict:
    return {
        "dataset": name,
        "root": str(root.relative_to(REPO_ROOT).as_posix()),
        "config": cfg,
        "images": len(records),
        "images_by_split": dict(Counter(r.split for r in records)),
        "sizes": checks.size_summary(infos, cfg["min_side_px"]),
        "corrupt_files": [records[i].rel for i, info in enumerate(infos) if info.error],
        "filename_patterns": checks.filename_patterns(r.rel for r in records),
    }


def finish(report: dict, out_dir: Path) -> None:
    report = {k: v for k, v in report.items()}
    if "boxes" in report:  # surowe wartości są tylko do wykresu
        report["boxes"] = {k: v for k, v in report["boxes"].items() if k != "aspect_values"}
    (out_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown(out_dir / "report.md", report)


# --- zbiory --------------------------------------------------------------------------

def audit_classification(cfg: dict, out_dir: Path, clean: bool) -> None:
    root = REPO_ROOT / cfg["datasets"]["classification"]["root"]
    rng = random.Random(cfg["seed"])

    print(f"Indeksowanie {root}")
    records, excluded = exclude(index_classification(root), cfg, "classification", clean)
    print(f"Skanowanie {len(records)} obrazów (MD5, pHash)")
    infos = scan_all(root, records, cfg["hash_size"])

    mapping, nonstandard = checks.map_labels(r.label for r in records)
    card_of = [mapping.get(r.label, r.label) for r in records]

    report = base_report("classification", root, cfg, records, infos)
    report |= {
        "label_mapping": mapping,
        "nonstandard_labels": nonstandard,
        "excluded": excluded,
        "class_unit": "obrazów",
        "class_counts": checks.class_counts(records, mapping),
        "csv": checks.check_classification_csv(root, records),
    }
    report |= duplicate_analysis(root, records, infos, card_of, card_of, cfg, out_dir, rng)

    print(f"Zapis wyników do {out_dir}")
    plot_class_hist(out_dir / "class_hist.png", report["class_counts"], "obrazów")
    plot_resolution(out_dir / "resolution.png", infos)
    readable = [i for i, info in enumerate(infos) if info.error is None]
    sample = sorted(rng.sample(readable, min(cfg["sample_size"], len(readable))))
    plot_sample_grid(out_dir / "sample_grid.png", root, records, card_of, sample)
    write_sample_csv(out_dir / "sample_grid.csv", records, card_of, sample)
    finish(report, out_dir)


def audit_detection(cfg: dict, out_dir: Path, clean: bool) -> None:
    root = REPO_ROOT / cfg["datasets"]["detection"]["root"]
    det = cfg["detection"]
    rng = random.Random(cfg["seed"])

    print(f"Indeksowanie {root}")
    records, orphan_labels = index_detection(root)
    records, excluded = exclude(records, cfg, "detection", clean)
    with (root / "data.yaml").open(encoding="utf-8") as f:
        class_names = yaml.safe_load(f)["names"]
    print(f"Skanowanie {len(records)} obrazów (MD5, pHash)")
    infos = scan_all(root, records, cfg["hash_size"])

    mapping, nonstandard = checks.map_labels(class_names)
    # ramka jako pseudo-rekord: class_counts liczy wtedy ramki, nie obrazy
    box_records = [
        ImageRecord(r.rel, r.split, class_names[b.cls])
        for r in records for b in r.boxes if 0 <= b.cls < len(class_names)
    ]
    label_of = [r.label for r in records]  # zbiór klas na obrazie
    title_of = [f"{len(r.boxes)} kart" for r in records]
    sessions = checks.capture_sessions([r.rel for r in records], det["session_gap_s"])
    sources = Counter(checks.source_name(r.rel) for r in records)

    report = base_report("detection", root, cfg, records, infos)
    report["config"] = cfg | {"session_gap_s": det["session_gap_s"]}
    report |= {
        "class_names": class_names,
        "label_mapping": mapping,
        "nonstandard_labels": nonstandard,
        "excluded": excluded,
        "class_unit": "ramek",
        "class_counts": checks.class_counts(box_records, mapping),
        "orphan_labels": orphan_labels,
        "boxes": checks.check_boxes(records, infos, len(class_names), det["min_box_area"],
                                    det["iou_duplicate"]),
        "sessions": checks.session_stats(sessions, [r.split for r in records]),
        "repeated_sources": sum(1 for n in sources.values() if n > 1),
    }
    report |= duplicate_analysis(root, records, infos, label_of, title_of, cfg, out_dir, rng)

    print(f"Zapis wyników do {out_dir}")
    plot_class_hist(out_dir / "class_hist.png", report["class_counts"], "ramek")
    plot_resolution(out_dir / "resolution.png", infos)
    plot_box_stats(out_dir / "box_stats.png", report["boxes"])
    readable = [i for i, info in enumerate(infos) if info.error is None]
    sample = sorted(rng.sample(readable, min(cfg["sample_size"], len(readable))))
    plot_sample_grid(out_dir / "sample_grid.png", root, records, title_of, sample, boxes=True)
    write_sample_csv(out_dir / "sample_grid.csv", records, title_of, sample)
    with (out_dir / "sessions.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "split", "session"])
        for r, s in zip(records, sessions):
            w.writerow([r.rel, r.split, "" if s is None else s])
    finish(report, out_dir)


AUDITS = {"classification": audit_classification, "detection": audit_detection}


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", choices=sorted(AUDITS))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--clean", action="store_true",
                        help="pomiń pliki z listy wykluczeń (zbiór oczyszczony)")
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    name = f"{args.dataset}_clean" if args.clean else args.dataset
    out_dir = REPO_ROOT / cfg["output_dir"] / name
    out_dir.mkdir(parents=True, exist_ok=True)
    AUDITS[args.dataset](cfg, out_dir, args.clean)

    print((out_dir / "report.md").read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
