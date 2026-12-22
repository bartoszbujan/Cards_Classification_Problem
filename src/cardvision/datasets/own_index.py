"""Lista własnych zdjęć z kartami, rozmiarem i parametrami potrzebnymi do anotacji (F7-T7)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

from cardvision.datasets.annotations import DECK_SIZES, focal_pixels


@dataclass(frozen=True)
class OwnPhoto:
    file: str
    session_id: str
    layout_id: str
    arrangement: str
    cards: tuple[str, ...]
    size: tuple[int, int]            # szerokość, wysokość
    focal: float                     # piksele
    card_size: tuple[float, float]   # mm


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def load_own_photos(metadata_dir: Path) -> list[OwnPhoto]:
    decks = {s["session_id"]: s["deck"] for s in _read(metadata_dir / "sessions.csv")}
    cards: dict[str, list[str]] = {}
    arrangements = {}
    for row in _read(metadata_dir / "layouts.csv"):
        cards.setdefault(row["layout_id"], []).append(row["card"])
        arrangements[row["layout_id"]] = row["arrangement"]
    photos = []
    for p in _read(metadata_dir / "photos.csv"):
        size = int(p["width"]), int(p["height"])
        photos.append(OwnPhoto(p["file"], p["session_id"], p["layout_id"],
                               arrangements[p["layout_id"]], tuple(cards[p["layout_id"]]), size,
                               focal_pixels(float(p["focal_35mm"]), *size),
                               DECK_SIZES[decks[p["session_id"]]]))
    return photos
