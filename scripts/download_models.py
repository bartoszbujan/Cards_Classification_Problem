"""Pobranie wag modeli wskazanych w konfiguracji pipeline'u.

Wagi pochodzą z wydania repozytorium, a ich sumy SHA-256 z ``models/weights.json``.
Pliki, które już są na miejscu i mają właściwą sumę, nie są pobierane ponownie.

    python scripts/download_models.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cardvision.config import ConfigError, SystemConfig, load_config
from cardvision.detection.yolo import YoloConfig
from cardvision.utils.experiment import REPO_ROOT
from cardvision.utils.release import ReleaseError, fetch, load_manifest


def required_weights(config: SystemConfig) -> list[str]:
    paths = [config.classifier_weights]
    if isinstance(config.detector_config, YoloConfig):
        paths.append(config.detector_config.weights)
    return paths


def main(argv: list[str] | None = None, root: Path = REPO_ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path,
                        default=REPO_ROOT / "configs" / "pipeline" / "default.yaml")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "models" / "weights.json")
    args = parser.parse_args(argv)
    try:
        manifest = load_manifest(args.manifest)
        for path in required_weights(load_config(args.config)):
            if path not in manifest:
                raise ReleaseError(f"Brak {path} w {args.manifest}")
            entry = manifest[path]
            print(f"{path} ({entry.size / 1e6:.1f} MB)")
            print("  pobrano" if fetch(entry, root) else "  już jest, suma zgodna")
    except (OSError, ConfigError, ReleaseError) as e:
        print(f"Błąd: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
