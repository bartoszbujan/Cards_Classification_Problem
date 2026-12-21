"""Układy kart do własnych zdjęć testowych (F7-T1).

Zapisuje ``data/metadata/layouts.csv`` (etykiety kart w układach) i ``layouts.md``
(ta sama lista w postaci wygodnej przy rozkładaniu kart).

    python scripts/build_layouts.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import yaml

from cardvision.datasets.layouts import Layout, build_layouts
from cardvision.labels import card_display

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs" / "data" / "layouts.yaml"
OUTPUT_DIR = REPO_ROOT / "data" / "metadata"

ARRANGEMENT_NAMES = {
    "straight": "osobno, prosto",
    "rotated": "osobno, obrócone",
    "overlap": "nachodzące",
    "fan": "wachlarz",
}


def write_csv(layouts: list[Layout], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["layout_id", "arrangement", "position", "card"])
        for layout in layouts:
            for position, card in enumerate(layout.cards, start=1):
                writer.writerow([layout.layout_id, layout.arrangement, position, card])


def write_markdown(layouts: list[Layout], path: Path) -> None:
    lines = [
        "# Układy kart",
        "",
        "Plik tworzony przez `scripts/build_layouts.py`. Karty proste: kolejność rzędami, od lewej",
        "do prawej i od góry. Karty obrócone: miejsce dowolne. Karty nachodzące i wachlarze: od spodu",
        "do wierzchu.",
        "",
        "| Układ | Ułożenie | Kart | Karty |",
        "|---|---|---|---|",
    ]
    for layout in layouts:
        cards = "  ".join(card_display(c) for c in layout.cards)
        lines.append(f"| {layout.layout_id} | {ARRANGEMENT_NAMES[layout.arrangement]} "
                     f"| {len(layout.cards)} | {cards} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    layouts = build_layouts(config["groups"], config["seed"])
    write_csv(layouts, OUTPUT_DIR / "layouts.csv")
    write_markdown(layouts, OUTPUT_DIR / "layouts.md")
    print(f"Układy: {len(layouts)}, karty: {sum(len(x.cards) for x in layouts)}")


if __name__ == "__main__":
    main()
