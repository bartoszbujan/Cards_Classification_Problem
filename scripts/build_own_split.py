"""Podział własnego zbioru na test i dostrajanie, całymi sesjami (F7-T9).

O przynależności decyduje kolumna ``split`` w ``data/metadata/sessions.csv``, bez losowania.
Powstają dwa pliki w ``data/splits/``:

- ``own_crops_v1.json``: wycinki dla klasyfikatora; karty zasłonięte osobno (``*_covered``),
- ``own_scenes_v1.json``: całe zdjęcia dla potoku.

    python scripts/build_own_split.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
METADATA = REPO_ROOT / "data" / "metadata"
OUTPUT = REPO_ROOT / "data" / "splits"

VERSION = "v1"
SPLITS = ("test", "tune")


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def own_splits(metadata: Path) -> tuple[dict, dict]:
    """Wycinki i zdjęcia podzielone według sesji: ``{podział: wpisy}``."""
    photos = read_csv(metadata / "photos.csv")
    # sesje z planu, które nie mają jeszcze zdjęć, nie wchodzą do podziału
    taken = {p["session_id"] for p in photos}
    split_of = {s["session_id"]: s["split"] for s in read_csv(metadata / "sessions.csv")
                if s["session_id"] in taken}
    unknown = set(split_of.values()) - set(SPLITS)
    if unknown:
        raise ValueError(f"Nieznany podział w sessions.csv: {sorted(unknown)}")
    crop_rows = read_csv(metadata / "crops.csv")

    # ten sam układ po obu stronach to te same karty w tym samym ustawieniu
    layouts = {s: {p["layout_id"] for p in photos if split_of[p["session_id"]] == s}
               for s in SPLITS}
    shared = layouts["test"] & layouts["tune"]
    if shared:
        raise ValueError(f"Układy w teście i dostrajaniu: {sorted(shared)}")

    crops = {name: [] for s in SPLITS for name in (s, f"{s}_covered")}
    cards: dict[str, list[str]] = {}
    for r in crop_rows:
        name = split_of[r["session_id"]] + ("" if float(r["visible"]) == 1 else "_covered")
        crops[name].append({"file": r["file"], "label": r["card"], "session": r["session_id"]})
        cards.setdefault(r["photo"], []).append(r["card"])
    if set(cards) != {p["file"] for p in photos}:
        raise ValueError("crops.csv i photos.csv opisują różne zdjęcia")

    scenes = {name: [] for name in SPLITS}
    for p in photos:
        scenes[split_of[p["session_id"]]].append(
            {"file": f"images/{p['file']}", "classes": sorted(cards[p["file"]]),
             "session": p["session_id"]})
    return crops, scenes


def write_split(path: Path, dataset: str, root: str, splits: dict[str, list[dict]]) -> None:
    """JSON z jednym plikiem na wiersz, w układzie pozostałych plików podziałów."""
    header = {"dataset": dataset, "version": VERSION, "root": root, "grouping": "sesje zdjęciowe",
              "sessions": {n: sorted({e["session"] for e in rows}) for n, rows in splits.items()},
              "images": {n: len(rows) for n, rows in splits.items()}}
    lines = [f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)},\n" for k, v in header.items()]
    parts = []
    for name, rows in splits.items():
        body = ",\n".join(f"    {json.dumps(e)}" for e in sorted(rows, key=lambda e: e["file"]))
        parts.append(f"    {json.dumps(name)}: [\n{body}\n    ]")
    text = "{\n" + "".join(lines) + '  "splits": {\n' + ",\n".join(parts) + "\n  }\n}\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def build(metadata: Path = METADATA, output: Path = OUTPUT) -> None:
    crops, scenes = own_splits(metadata)
    write_split(output / f"own_crops_{VERSION}.json", "own_crops", "data/own/crops", crops)
    write_split(output / f"own_scenes_{VERSION}.json", "own_scenes", "data/own", scenes)
    for name, rows in crops.items():
        print(f"wycinki {name}: {len(rows)}, klas: {len({e['label'] for e in rows})}")
    for name, rows in scenes.items():
        print(f"zdjęcia {name}: {len(rows)}, kart: {sum(len(e['classes']) for e in rows)}")


if __name__ == "__main__":
    build()
