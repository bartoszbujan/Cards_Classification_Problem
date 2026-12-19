"""Kontrola wygenerowanego zbioru scen syntetycznych (F5-T3).

Sprawdza zgodność anotacji YOLO z ``scenes.jsonl``, zbiera rozkłady (liczba kart na scenę,
pochylenie, widoczna część karty, wielkość ramek, źródła wycinków, tła), zapisuje
``stats.json`` i wykres do dokumentacji oraz plansze z naniesionymi ramkami dla losowej
próbki scen do przeglądu ręcznego.

    python scripts/inspect_synthetic.py data/synthetic/v1 --sample 50
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
PREVIEW_ROOT = REPO_ROOT / "data" / "interim" / "preview" / "synthetic"
FIGURE_DIR = REPO_ROOT / "docs" / "img" / "dataset"


def read_image(path: Path) -> np.ndarray:
    # imdecode/imencode zamiast imread/imwrite: ścieżka repozytorium zawiera znaki spoza ASCII
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Nie udało się wczytać {path}")
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    ok, buf = cv2.imencode(path.suffix, image)
    if not ok:
        raise OSError(f"Nie udało się zakodować obrazu {path}")
    buf.tofile(path)


def check_scene(scene: dict, label_path: Path, size: int, tol: float = 1e-4) -> list[str]:
    """Rozbieżności między plikiem anotacji a parametrami sceny."""
    if not label_path.exists():
        return ["brak pliku anotacji"]
    rows = [line.split() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != len(scene["cards"]):
        return [f"{len(rows)} wierszy anotacji, {len(scene['cards'])} kart"]
    problems = []
    for row, card in zip(rows, scene["cards"]):
        cls, cx, cy, w, h = row[0], *(float(v) for v in row[1:])
        x0, y0, x1, y1 = card["bbox"]
        expected = ((x0 + x1) / 2 / size, (y0 + y1) / 2 / size, (x1 - x0) / size, (y1 - y0) / size)
        if cls != "0":
            problems.append(f"klasa {cls}")
        if not all(0 <= v <= 1 for v in (cx, cy, w, h)) or w <= 0 or h <= 0:
            problems.append(f"ramka poza obrazem: {row}")
        if max(abs(a - b) for a, b in zip((cx, cy, w, h), expected)) > tol:
            problems.append(f"ramka niezgodna z scenes.jsonl: {row}")
    return problems


def percentiles(values, q=(5, 25, 50, 75, 95)) -> dict:
    return {f"p{p}": round(float(v), 3) for p, v in zip(q, np.percentile(values, q))}


def collect_stats(scenes: list[dict], size: int) -> dict:
    cards = [c for s in scenes for c in s["cards"]]
    long_side = [max(c["bbox"][2] - c["bbox"][0], c["bbox"][3] - c["bbox"][1]) / size for c in cards]
    visible = [c["visible"] for c in cards]
    backgrounds = Counter("procedural" if s["background"].startswith("procedural") else "photo" for s in scenes)
    labels = Counter(c["label"] for c in cards)
    return {
        "scenes": len(scenes),
        "cards": len(cards),
        "cards_per_scene": dict(sorted(Counter(len(s["cards"]) for s in scenes).items())),
        "scenes_with_fewer_cards_than_requested": sum(len(s["cards"]) < s["cards_requested"] for s in scenes),
        "tilt_deg": percentiles([s["tilt_deg"] for s in scenes]),
        "box_long_side": percentiles(long_side),
        "visible": percentiles(visible),
        "occluded_cards": sum(v < 1 for v in visible),
        "sources": dict(Counter(c["source"] for c in cards)),
        "backgrounds": dict(backgrounds),
        "background_files": len({s["background"] for s in scenes if not s["background"].startswith("procedural")}),
        "pattern_backgrounds": sum(s["background"] == "procedural:pattern" for s in scenes),
        "empty_scenes": sum(not s["cards"] for s in scenes),
        # zbiory v1 i v2 nie mają pola distractors
        "scenes_with_distractors": sum(bool(s.get("distractors")) for s in scenes),
        "distractors": dict(Counter(d["kind"] for s in scenes for d in s.get("distractors", []))),
        "labels": {"classes": len(labels), "min": min(labels.values()), "max": max(labels.values())},
    }


def plot_distributions(scenes: list[dict], path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    n_cards = [len(s["cards"]) for s in scenes]
    axes[0].hist(n_cards, bins=np.arange(-0.5, max(n_cards) + 1.5), color="#4c72b0", rwidth=0.85)
    axes[0].set(xlabel="liczba kart na scenę", ylabel="liczba scen")
    axes[1].hist([s["tilt_deg"] for s in scenes], bins=12, color="#4c72b0", rwidth=0.85)
    axes[1].set(xlabel="pochylenie kamery [°]")
    axes[2].hist([c["visible"] for s in scenes for c in s["cards"]], bins=20, color="#4c72b0", rwidth=0.85)
    axes[2].set(xlabel="widoczna część karty", ylabel="liczba kart")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def draw(image: np.ndarray, scene: dict) -> np.ndarray:
    vis = image.copy()
    for d in scene.get("distractors", []):
        cv2.polylines(vis, [np.round(d["corners"]).astype(np.int32)], True, (200, 0, 200), 1)
    for c in scene["cards"]:
        x0, y0, x1, y1 = (round(v) for v in c["bbox"])
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 220, 0), 2)
        cv2.polylines(vis, [np.round(c["corners"]).astype(np.int32)], True, (255, 120, 0), 1)
    cv2.putText(vis, f"{scene['image']}  tilt {scene['tilt_deg']:.0f}", (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return vis


def contact_sheets(tiles: list[np.ndarray], out_dir: Path, per_sheet: int = 10, cols: int = 5) -> None:
    tile = 384
    for k in range(0, len(tiles), per_sheet):
        part = [cv2.resize(t, (tile, tile), interpolation=cv2.INTER_AREA) for t in tiles[k:k + per_sheet]]
        part += [np.zeros_like(part[0])] * (-len(part) % cols)
        rows = [np.hstack(part[r:r + cols]) for r in range(0, len(part), cols)]
        write_image(out_dir / f"sheet_{k // per_sheet:02d}.jpg", np.vstack(rows))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="katalog zbioru, np. data/synthetic/v1")
    parser.add_argument("--sample", type=int, default=50, help="liczba scen do przeglądu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    root = args.dataset if args.dataset.is_absolute() else REPO_ROOT / args.dataset
    scenes = [json.loads(line) for line in (root / "scenes.jsonl").read_text(encoding="utf-8").splitlines()]
    size = read_image(root / "images" / scenes[0]["image"]).shape[1]

    problems = {}
    for s in scenes:
        found = check_scene(s, root / "labels" / (Path(s["image"]).stem + ".txt"), size)
        if not (root / "images" / s["image"]).exists():
            found.append("brak obrazu")
        if found:
            problems[s["image"]] = found
    n_images = len(list((root / "images").glob("*.jpg")))

    stats = collect_stats(scenes, size)
    stats["images_on_disk"] = n_images
    stats["scenes_with_problems"] = len(problems)
    (root / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_distributions(scenes, FIGURE_DIR / f"synthetic_{root.name}.png")

    sample = random.Random(args.seed).sample(scenes, min(args.sample, len(scenes)))
    out_dir = PREVIEW_ROOT / root.name
    out_dir.mkdir(parents=True, exist_ok=True)
    contact_sheets([draw(read_image(root / "images" / s["image"]), s) for s in sample], out_dir)

    print(json.dumps(stats, indent=2, ensure_ascii=False))
    for name, found in list(problems.items())[:20]:
        print(f"{name}: {'; '.join(found)}", file=sys.stderr)
    print(f"Próbka {len(sample)} scen: {out_dir}")
    return 1 if problems or n_images != len(scenes) else 0


if __name__ == "__main__":
    sys.exit(main())
