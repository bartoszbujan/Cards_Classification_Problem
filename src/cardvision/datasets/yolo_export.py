"""Eksport zbioru detekcyjnego do układu Ultralytics z jedną klasą "card" (F5-T1).

Detektor ma tylko wskazać położenie karty - jej wartość i kolor rozpoznaje klasyfikator,
dlatego wszystkie klasy źródłowe są sprowadzane do ``0``. Pliki są rozkładane według
podziału z ``data/splits/detection_<wersja>.json``, a nie według podziału autora zbioru.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from cardvision.datasets.index import Box, read_yolo_labels

SPLIT_NAMES = ("train", "val", "test")
CLASS_NAMES = ["card"]


@dataclass
class ExportSummary:
    images: dict[str, int] = field(default_factory=dict)
    boxes: dict[str, int] = field(default_factory=dict)


def format_label(boxes: tuple[Box, ...]) -> str:
    """Wiersze anotacji YOLO z klasą sprowadzoną do 0."""
    return "".join(f"0 {b.cx:.6f} {b.cy:.6f} {b.w:.6f} {b.h:.6f}\n" for b in boxes)


def label_path_for(image_rel: str) -> str:
    """Ścieżka anotacji dla obrazu w układzie ``[<podział>/]images/<plik>``."""
    parts = Path(image_rel).parts
    if len(parts) < 2 or parts[-2] != "images":
        raise ValueError(f"Nieoczekiwany układ ścieżki obrazu: {image_rel}")
    return Path(*parts[:-2], "labels", Path(parts[-1]).stem + ".txt").as_posix()


def export_single_class(split_file: Path, source_root: Path, out_dir: Path) -> ExportSummary:
    """Kopiuje obrazy i zapisuje jednoklasowe anotacje oraz ``dataset.yaml``.

    Katalog wyjściowy jest czyszczony przed eksportem, żeby nie zostały w nim pliki
    z poprzedniej wersji podziału.
    """
    split = json.loads(Path(split_file).read_text(encoding="utf-8"))
    if out_dir.exists():
        shutil.rmtree(out_dir)

    summary = ExportSummary()
    for name in SPLIT_NAMES:
        img_out, lab_out = out_dir / "images" / name, out_dir / "labels" / name
        img_out.mkdir(parents=True)
        lab_out.mkdir(parents=True)
        n_boxes = 0
        for entry in split["splits"][name]:
            src_img = source_root / entry["file"]
            src_lab = source_root / label_path_for(entry["file"])
            boxes, bad = read_yolo_labels(src_lab) if src_lab.exists() else ((), ())
            if bad:
                raise ValueError(f"Nieczytelne wiersze anotacji w {src_lab}: {bad}")
            dst_img = img_out / src_img.name
            if dst_img.exists():
                raise FileExistsError(f"Powtórzona nazwa pliku w podziale {name}: {src_img.name}")
            shutil.copy2(src_img, dst_img)
            (lab_out / f"{src_img.stem}.txt").write_text(format_label(boxes), encoding="utf-8")
            n_boxes += len(boxes)
        summary.images[name] = len(split["splits"][name])
        summary.boxes[name] = n_boxes

    write_dataset_yaml(out_dir, split.get("version", "?"))
    return summary


def write_dataset_yaml(out_dir: Path, version: str) -> Path:
    # ścieżka bezwzględna: względną Ultralytics rozwiązuje wobec własnego datasets_dir,
    # a nie wobec położenia pliku yaml
    cfg = {
        "path": out_dir.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
        "split_version": version,
    }
    path = out_dir / "dataset.yaml"
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return path


def check_against_split(summary: ExportSummary, split_file: Path) -> list[str]:
    """Rozbieżności liczby obrazów i boxów względem pliku podziału."""
    split = json.loads(Path(split_file).read_text(encoding="utf-8"))
    problems = []
    for name in SPLIT_NAMES:
        for key, got in (("images", summary.images[name]), ("boxes", summary.boxes[name])):
            expected = split.get(key, {}).get(name)
            if expected is not None and expected != got:
                problems.append(f"{name}/{key}: oczekiwano {expected}, jest {got}")
    return problems
