"""Kopia wag YOLO do publikacji: bez ścieżek lokalnych i informacji o repozytorium.

Ultralytics zapisuje w punkcie kontrolnym bezwzględne ścieżki z treningu. Ścieżki wewnątrz
repozytorium są zamieniane na względne, parametry sieci pozostają bez zmian.

    python scripts/export_weights.py models/detector/model.pt models/detector/model_release.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from cardvision.utils.experiment import REPO_ROOT


def relative_paths(value, root: str):
    """Zamienia ścieżki zaczynające się od ``root`` na względne, także w zagnieżdżonych danych."""
    if isinstance(value, dict):
        return {k: relative_paths(v, root) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(relative_paths(v, root) for v in value)
    if isinstance(value, str) and value.startswith(root):
        return value[len(root):].lstrip("\\/").replace("\\", "/")
    return value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args(argv)
    if args.target.exists():
        parser.error(f"plik już istnieje: {args.target}")

    # plik zawiera obiekt modelu, więc weights_only=False; tylko dla własnych wag
    checkpoint = torch.load(args.source, map_location="cpu", weights_only=False)
    root = str(REPO_ROOT)
    model = checkpoint["model"]
    for name in ("args", "pt_path"):
        if hasattr(model, name):
            setattr(model, name, relative_paths(getattr(model, name), root))
    checkpoint = {k: v if k == "model" else relative_paths(v, root)
                  for k, v in checkpoint.items() if k != "git"}
    torch.save(checkpoint, args.target)
    print(args.target)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
