"""Wczytanie zbiorów publicznych do wspólnej listy rekordów."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# podziały w kolejności, w jakiej podają je autorzy obu zbiorów
SPLITS = ("train", "valid", "test")


@dataclass(frozen=True)
class ImageRecord:
    rel: str      # ścieżka względem katalogu zbioru, z ukośnikami "/"
    split: str    # podział nadany przez autora zbioru
    label: str    # etykieta w postaci ze zbioru, przed mapowaniem na kod kanoniczny


def index_classification(root: str | Path) -> list[ImageRecord]:
    """Rekordy zbioru o układzie ``<podział>/<klasa>/<obraz>``, posortowane po ścieżce."""
    root = Path(root)
    records = []
    for split in SPLITS:
        split_dir = root / split
        if not split_dir.is_dir():
            continue
        for path in split_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
                rel = path.relative_to(root)
                records.append(ImageRecord(rel.as_posix(), split, rel.parts[1]))
    if not records:
        raise FileNotFoundError(f"Brak obrazów w {root}")
    return sorted(records, key=lambda r: r.rel)


@dataclass(frozen=True)
class Box:
    cls: int
    cx: float     # współrzędne YOLO, znormalizowane do [0, 1]
    cy: float
    w: float
    h: float


@dataclass(frozen=True)
class DetectionRecord:
    rel: str                  # ścieżka obrazu względem katalogu zbioru
    split: str
    label_rel: str | None     # plik anotacji; None, gdy go brak
    boxes: tuple[Box, ...]
    bad_lines: tuple[str, ...] = ()   # wiersze anotacji, których nie da się odczytać

    @property
    def label(self) -> str:
        """Zbiór klas na obrazie jako tekst - do porównań par podobnych obrazów."""
        return ",".join(str(c) for c in sorted({b.cls for b in self.boxes}))


def read_yolo_labels(path: Path) -> tuple[tuple[Box, ...], tuple[str, ...]]:
    boxes, bad = [], []
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            if len(parts) != 5:
                raise ValueError
            cls = int(parts[0])
            boxes.append(Box(cls, *(float(v) for v in parts[1:])))
        except ValueError:
            bad.append(line)
    return tuple(boxes), tuple(bad)


def index_detection(root: str | Path) -> tuple[list[DetectionRecord], list[str]]:
    """Rekordy zbioru YOLO o układzie ``<podział>/images`` + ``<podział>/labels``.

    Zwraca też pliki anotacji bez odpowiadającego im obrazu.
    """
    root = Path(root)
    records, orphan_labels = [], []
    for split in SPLITS:
        img_dir, lab_dir = root / split / "images", root / split / "labels"
        if not img_dir.is_dir():
            continue
        stems = set()
        for path in sorted(img_dir.iterdir()):
            if not (path.is_file() and path.suffix.lower() in IMAGE_EXTS):
                continue
            stems.add(path.stem)
            label_path = lab_dir / f"{path.stem}.txt"
            if label_path.exists():
                boxes, bad = read_yolo_labels(label_path)
                label_rel = label_path.relative_to(root).as_posix()
            else:
                boxes, bad, label_rel = (), (), None
            records.append(DetectionRecord(
                path.relative_to(root).as_posix(), split, label_rel, boxes, bad))
        if lab_dir.is_dir():
            orphan_labels += [p.relative_to(root).as_posix()
                              for p in sorted(lab_dir.glob("*.txt")) if p.stem not in stems]
    if not records:
        raise FileNotFoundError(f"Brak obrazów w {root}")
    return records, orphan_labels


EXCLUSION_COLUMNS = ("dataset", "file", "reason", "comment")


def load_exclusions(path: str | Path, dataset: str) -> dict[str, str]:
    """Wykluczenia jednego zbioru z ``exclusions.csv``: ścieżka pliku -> powód (F2-T6)."""
    with Path(path).open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != EXCLUSION_COLUMNS:
            raise ValueError(f"{path}: oczekiwane kolumny {EXCLUSION_COLUMNS}")
        excluded = {}
        for row in reader:
            if row["dataset"] != dataset:
                continue
            if row["file"] in excluded:
                raise ValueError(f"{path}: plik {row['file']} wykluczony dwa razy")
            excluded[row["file"]] = row["reason"]
    return excluded


def apply_exclusions(records, excluded: dict[str, str]):
    """Rekordy bez wykluczonych plików; wpis bez pliku w zbiorze to błąd listy, nie cisza."""
    present = {r.rel for r in records}
    unknown = sorted(set(excluded) - present)
    if unknown:
        raise ValueError(f"Wykluczenia wskazują pliki spoza zbioru: {unknown[:5]}")
    return [r for r in records if r.rel not in excluded]
