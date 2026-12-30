"""Podział własnego zbioru na test i dostrajanie, całymi sesjami (F7-T9).

O przynależności decyduje kolumna ``split`` w ``data/metadata/sessions.csv``, bez losowania.
W ``data/splits/`` powstają dwa pliki na wersję:

- ``own_crops_<wersja>.json``: wycinki dla klasyfikatora; karty zasłonięte osobno (``*_covered``),
- ``own_scenes_<wersja>.json``: całe zdjęcia dla potoku.

Wersja v2 to v1 bez zmian i dodatkowo zdjęcia pod kątem (F7-T13): ``tune_angle`` do poprawiania
detektora i ``test_angle`` tylko do końcowego pomiaru. Wersja v3 dodaje drugą sesję kart
nachodzących ``test_overlap`` (F10-T5b), też tylko do końcowego pomiaru.

    python scripts/build_own_split.py
"""

from __future__ import annotations

import csv
import json
from itertools import combinations
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
METADATA = REPO_ROOT / "data" / "metadata"
OUTPUT = REPO_ROOT / "data" / "splits"

VERSIONS = {"v1": ("test", "tune"), "v2": ("test", "tune", "tune_angle", "test_angle"),
            "v3": ("test", "tune", "tune_angle", "test_angle", "test_overlap")}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def own_splits(metadata: Path, version: str = "v1") -> tuple[dict, dict]:
    """Wycinki i zdjęcia podzielone według sesji: ``{podział: wpisy}``."""
    splits = VERSIONS[version]
    photos = read_csv(metadata / "photos.csv")
    # sesje z planu, które nie mają jeszcze zdjęć, nie wchodzą do podziału
    taken = {p["session_id"] for p in photos}
    split_of = {s["session_id"]: s["split"] for s in read_csv(metadata / "sessions.csv")
                if s["session_id"] in taken}
    unknown = set(split_of.values()) - {name for names in VERSIONS.values() for name in names}
    if unknown:
        raise ValueError(f"Nieznany podział w sessions.csv: {sorted(unknown)}")
    split_of = {session: name for session, name in split_of.items() if name in splits}
    photos = [p for p in photos if p["session_id"] in split_of]
    crop_rows = [r for r in read_csv(metadata / "crops.csv") if r["session_id"] in split_of]

    # ten sam układ po obu stronach to te same karty w tym samym ustawieniu
    layouts = {s: {p["layout_id"] for p in photos if split_of[p["session_id"]] == s}
               for s in splits}
    for a, b in combinations(splits, 2):
        shared = layouts[a] & layouts[b]
        if shared:
            raise ValueError(f"Te same układy w {a} i {b}: {sorted(shared)}")

    crops = {name: [] for s in splits for name in (s, f"{s}_covered")}
    cards: dict[str, list[str]] = {}
    for r in crop_rows:
        name = split_of[r["session_id"]] + ("" if float(r["visible"]) == 1 else "_covered")
        crops[name].append({"file": r["file"], "label": r["card"], "session": r["session_id"]})
        cards.setdefault(r["photo"], []).append(r["card"])
    if set(cards) != {p["file"] for p in photos}:
        raise ValueError("crops.csv i photos.csv opisują różne zdjęcia")

    scenes = {name: [] for name in splits}
    for p in photos:
        scenes[split_of[p["session_id"]]].append(
            {"file": f"images/{p['file']}", "classes": sorted(cards[p["file"]]),
             "session": p["session_id"]})
    return crops, scenes


def write_split(path: Path, dataset: str, version: str, root: str,
                splits: dict[str, list[dict]]) -> None:
    """JSON z jednym plikiem na wiersz, w układzie pozostałych plików podziałów."""
    header = {"dataset": dataset, "version": version, "root": root, "grouping": "sesje zdjęciowe",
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
    for version in VERSIONS:
        crops, scenes = own_splits(metadata, version)
        write_split(output / f"own_crops_{version}.json", "own_crops", version, "data/own/crops", crops)
        write_split(output / f"own_scenes_{version}.json", "own_scenes", version, "data/own", scenes)
    for name, rows in crops.items():
        print(f"wycinki {name}: {len(rows)}, klas: {len({e['label'] for e in rows})}")
    for name, rows in scenes.items():
        print(f"zdjęcia {name}: {len(rows)}, kart: {sum(len(e['classes']) for e in rows)}")


if __name__ == "__main__":
    build()
