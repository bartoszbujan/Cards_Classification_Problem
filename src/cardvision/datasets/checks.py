"""Kontrole audytu danych (sekcja 5.3 planu, F2-T4).

Funkcje tylko liczą i zwracają wyniki - niczego nie usuwają ani nie zmieniają
w danych. Decyzje o wykluczeniach zapadają osobno (F2-T6).
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from itertools import combinations
from pathlib import Path

import numpy as np
from PIL import Image

from cardvision import labels
from cardvision.datasets.hashing import group_pairs, phash_variants
from cardvision.datasets.index import ImageRecord


@dataclass
class ImageInfo:
    width: int = 0
    height: int = 0
    mode: str = ""
    md5: str = ""
    hashes: dict[str, int] = field(default_factory=dict)
    error: str | None = None


def scan_image(path: Path, hash_size: int = 8) -> ImageInfo:
    """Jedno otwarcie pliku: rozmiar, tryb, MD5 i warianty pHash."""
    try:
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as img:
            img.load()
            info = ImageInfo(img.width, img.height, img.mode, hashlib.md5(data).hexdigest())
            info.hashes = phash_variants(img.convert("RGB"), hash_size)
        return info
    except Exception as exc:  # uszkodzony plik to wynik kontroli, nie błąd skryptu
        return ImageInfo(error=f"{type(exc).__name__}: {exc}")


def size_summary(infos: list[ImageInfo], min_side: int) -> dict:
    ok = [i for i in infos if i.error is None]
    sizes = Counter(f"{i.width}x{i.height}" for i in ok)
    aspects = np.array([i.height / i.width for i in ok]) if ok else np.zeros(0)
    return {
        "readable": len(ok),
        "corrupt": len(infos) - len(ok),
        "sizes": dict(sizes.most_common()),
        "modes": dict(Counter(i.mode for i in ok)),
        "below_min_side": sum(min(i.width, i.height) < min_side for i in ok),
        "aspect_h_over_w": {
            "min": float(aspects.min()) if len(aspects) else None,
            "max": float(aspects.max()) if len(aspects) else None,
            "mean": float(aspects.mean()) if len(aspects) else None,
        },
    }


def map_labels(raw_labels) -> tuple[dict[str, str], dict[str, int]]:
    """Mapowanie etykiet zbioru na kody kanoniczne i etykiety spoza standardu z licznością."""
    counts = Counter(raw_labels)
    mapping, nonstandard = {}, {}
    for raw, n in sorted(counts.items()):
        try:
            mapping[raw] = labels.parse_label(raw)
        except ValueError:
            nonstandard[raw] = n
    return mapping, nonstandard


def class_counts(records: list[ImageRecord], mapping: dict[str, str]) -> dict:
    """Liczność każdej z 52 klas w każdym podziale oraz klasy nieobecne."""
    per_split: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        if r.label in mapping:
            per_split[r.split][mapping[r.label]] += 1
    result = {}
    for split, counts in per_split.items():
        values = [counts.get(card, 0) for card in labels.CARDS]
        result[split] = {
            "counts": {card: counts.get(card, 0) for card in labels.CARDS},
            "missing": [card for card in labels.CARDS if counts.get(card, 0) == 0],
            "min": min(values),
            "max": max(values),
            "mean": float(np.mean(values)),
        }
    return result


def check_classification_csv(root: Path, records: list[ImageRecord]) -> dict:
    """Zgodność ``cards.csv`` autora z plikami na dysku."""
    csv_path = root / "cards.csv"
    if not csv_path.exists():
        return {"present": False}
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    on_disk = {r.rel: r for r in records}
    in_csv = {row["filepaths"]: row for row in rows}
    label_mismatch = [
        p for p, row in in_csv.items()
        if p in on_disk and row["labels"] != on_disk[p].label
    ]
    split_mismatch = [
        p for p, row in in_csv.items()
        if p in on_disk and row["data set"] != on_disk[p].split
    ]
    return {
        "present": True,
        "rows": len(rows),
        "duplicate_rows": len(rows) - len(in_csv),
        "missing_on_disk": sorted(set(in_csv) - set(on_disk)),
        "missing_in_csv": sorted(set(on_disk) - set(in_csv)),
        "label_mismatch": sorted(label_mismatch),
        "split_mismatch": sorted(split_mismatch),
    }


def exact_duplicates(infos: list[ImageInfo]) -> list[list[int]]:
    """Grupy indeksów plików o identycznej zawartości (MD5)."""
    by_md5: dict[str, list[int]] = defaultdict(list)
    for i, info in enumerate(infos):
        if info.error is None:
            by_md5[info.md5].append(i)
    return [idx for idx in by_md5.values() if len(idx) > 1]


def pair_split_key(split_a: str, split_b: str, order) -> str:
    a, b = sorted((split_a, split_b), key=list(order).index)
    return a if a == b else f"{a}×{b}"


def near_duplicate_stats(
    pairs: list[tuple[int, int, int]],
    splits: list[str],
    thresholds,
    split_order,
) -> dict:
    """Liczby par i grup prawie identycznych obrazów dla kolejnych progów.

    Klucze ``a×b`` to pary obrazów z różnych podziałów autora - każda taka para
    oznacza potencjalny przeciek w gotowym podziale.
    """
    n = len(splits)
    result = {}
    for t in thresholds:
        selected = [p for p in pairs if p[2] <= t]
        by_split = Counter(pair_split_key(splits[i], splits[j], split_order) for i, j, _ in selected)
        groups = group_pairs(n, selected)
        sizes = Counter(groups.tolist())
        multi = [s for s in sizes.values() if s > 1]
        result[str(t)] = {
            "pairs": len(selected),
            "pairs_by_split": dict(by_split),
            "images_in_pairs": len({k for i, j, _ in selected for k in (i, j)}),
            "groups_with_2plus": len(multi),
            "largest_group": max(multi, default=1),
        }
    return result


def split_pairs(split_order) -> list[str]:
    """Wszystkie klucze par podziałów, np. ``train×valid``."""
    return [f"{a}×{b}" for a, b in combinations(split_order, 2)]


def filename_patterns(rel_paths, top: int = 10) -> dict[str, int]:
    """Najczęstsze wzorce nazw plików (cyfry zamienione na ``#``).

    Nazwy typu ``img_12_aug3.jpg`` czy ``x.rf.<hash>.jpg`` zdradzają augmentowane kopie
    albo wielokrotny eksport tego samego zdjęcia.
    """
    names = (re.sub(r"\.rf\.[0-9a-f]+", ".rf.<hash>", Path(p).name) for p in rel_paths)
    return dict(Counter(re.sub(r"\d+", "#", n) for n in names).most_common(top))


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a.cx - a.w / 2, a.cy - a.h / 2, a.cx + a.w / 2, a.cy + a.h / 2
    bx0, by0, bx1, by1 = b.cx - b.w / 2, b.cy - b.h / 2, b.cx + b.w / 2, b.cy + b.h / 2
    iw = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ih = max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a.w * a.h + b.w * b.h - inter
    return inter / union if union > 0 else 0.0


def check_boxes(
    records,
    infos: list[ImageInfo],
    n_classes: int,
    min_area: float,
    iou_duplicate: float,
    eps: float = 1e-6,
) -> dict:
    """Walidacja anotacji YOLO i statystyki ramek.

    ``min_area`` to minimalne pole ramki jako ułamek pola obrazu. Statystyki rozmiaru
    liczone są w pikselach, bo obrazy mogły być rozciągnięte do kwadratu przez autora.
    """
    problems: dict[str, list[str]] = defaultdict(list)
    per_image = Counter()
    aspects, areas = [], []
    for rec, info in zip(records, infos):
        if rec.label_rel is None:
            problems["missing_label_file"].append(rec.rel)
        elif not rec.boxes and not rec.bad_lines:
            problems["empty_label_file"].append(rec.rel)
        for line in rec.bad_lines:
            problems["malformed_line"].append(f"{rec.label_rel}: {line}")
        per_image[len(rec.boxes)] += 1
        for k, b in enumerate(rec.boxes):
            where = f"{rec.rel}#{k}"
            if not 0 <= b.cls < n_classes:
                problems["unknown_class"].append(where)
            if b.w <= 0 or b.h <= 0:
                problems["non_positive_size"].append(where)
                continue
            if (b.cx - b.w / 2 < -eps or b.cy - b.h / 2 < -eps
                    or b.cx + b.w / 2 > 1 + eps or b.cy + b.h / 2 > 1 + eps):
                problems["out_of_frame"].append(where)
            if b.w * b.h < min_area:
                problems["too_small"].append(where)
            areas.append(b.w * b.h)
            if info.error is None:
                aspects.append((b.h * info.height) / (b.w * info.width))
        for (i, a), (j, b) in combinations(enumerate(rec.boxes), 2):
            if _iou(a, b) > iou_duplicate:
                problems["duplicate_box"].append(f"{rec.rel}#{i}~{j}")

    def summary(values):
        if not values:
            return None
        arr = np.asarray(values)
        return {"min": float(arr.min()), "p5": float(np.percentile(arr, 5)),
                "median": float(np.median(arr)), "p95": float(np.percentile(arr, 95)),
                "max": float(arr.max())}

    return {
        "boxes": int(sum(k * v for k, v in per_image.items())),
        "boxes_per_image": dict(sorted(per_image.items())),
        "problem_counts": {k: len(v) for k, v in sorted(problems.items())},
        "problems": {k: v for k, v in sorted(problems.items())},
        "aspect_h_over_w_px": summary(aspects),
        "area_fraction": summary(areas),
        "aspect_values": aspects,
    }


_TIMESTAMP = re.compile(r"(\d{8})_(\d{6})")


def capture_sessions(rel_paths, max_gap_s: float) -> list[int | None]:
    """Numer serii zdjęć dla każdego pliku na podstawie znacznika czasu w nazwie.

    Nazwy typu ``IMG_20220316_134551`` zawierają czas wykonania zdjęcia. Zdjęcia
    zrobione w odstępie nie większym niż ``max_gap_s`` należą do jednej serii - są
    to zwykle prawie te same ujęcia, więc seria nie powinna być dzielona między
    podziały. Pliki bez znacznika czasu dostają ``None``.
    """
    rel_paths = list(rel_paths)
    stamps = []
    for k, rel in enumerate(rel_paths):
        m = _TIMESTAMP.search(Path(rel).name)
        if m:
            stamps.append((datetime.strptime("".join(m.groups()), "%Y%m%d%H%M%S"), k))
    sessions: list[int | None] = [None] * len(rel_paths)
    current, previous = -1, None
    for stamp, k in sorted(stamps):
        if previous is None or (stamp - previous).total_seconds() > max_gap_s:
            current += 1
        sessions[k] = current
        previous = stamp
    return sessions


def session_stats(sessions: list[int | None], splits: list[str]) -> dict:
    """Liczba serii, ich rozmiary i serie rozdzielone między różne podziały."""
    members: dict[int, list[int]] = defaultdict(list)
    for k, s in enumerate(sessions):
        if s is not None:
            members[s].append(k)
    sizes = [len(v) for v in members.values()]
    mixed = {s: sorted({splits[k] for k in v}) for s, v in members.items()
             if len({splits[k] for k in v}) > 1}
    return {
        "with_timestamp": sum(s is not None for s in sessions),
        "sessions": len(members),
        "size_min": min(sizes, default=0),
        "size_median": float(np.median(sizes)) if sizes else 0.0,
        "size_max": max(sizes, default=0),
        "sessions_across_splits": len(mixed),
        "images_in_mixed_sessions": sum(len(members[s]) for s in mixed),
        "mixed_split_combinations": dict(Counter("+".join(v) for v in mixed.values())),
    }


def source_name(name: str) -> str:
    """Nazwa oryginalnego zdjęcia z nazwy eksportu Roboflow (``x_jpg.rf.<hash>.jpg`` -> ``x``)."""
    stem = Path(name).name.split(".rf.")[0]
    return re.sub(r"_(jpg|jpeg|png)$", "", stem, flags=re.IGNORECASE)
