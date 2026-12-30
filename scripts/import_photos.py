"""Import własnych zdjęć testowych (F7-T5).

Zdjęcia HEIC z ``data/own/photos/<sesja>/`` zapisuje jako ``data/own/images/<sesja>_<układ>.jpg``
i tworzy ich listę ``data/metadata/photos.csv``. Oryginały nie są zmieniane.

    python scripts/import_photos.py
    python scripts/import_photos.py --new      # tylko zdjęcia, których jeszcze nie ma
"""

from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from cardvision.datasets.own_photos import PhotoImportError, convert_photo, match_photos

REPO_ROOT = Path(__file__).resolve().parents[1]
SESSIONS = REPO_ROOT / "data" / "metadata" / "sessions.csv"
PHOTOS_DIR = REPO_ROOT / "data" / "own" / "photos"
OUTPUT_DIR = REPO_ROOT / "data" / "own" / "images"
MANIFEST = REPO_ROOT / "data" / "metadata" / "photos.csv"


def import_photos(sessions_csv: Path, photos_dir: Path, output_dir: Path, manifest: Path,
                  overwrite: bool = False, workers: int = 4, only_new: bool = False) -> list[dict]:
    with sessions_csv.open(encoding="utf-8", newline="") as f:
        photos = match_photos(list(csv.DictReader(f)), photos_dir)
    kept: list[dict] = []
    if only_new and manifest.exists():
        # zdjęcia mają już anotacje, więc dodanie sesji nie może ich zapisywać od nowa
        with manifest.open(encoding="utf-8", newline="") as f:
            kept = list(csv.DictReader(f))
        done = {row["file"] for row in kept}
        photos = [p for p in photos if p.file_name not in done]
        if not photos:
            return kept
        manifest_check = []
    else:
        manifest_check = [manifest]
    existing = [p for p in [*manifest_check, *(output_dir / x.file_name for x in photos)] if p.exists()]
    if existing and not overwrite:
        raise FileExistsError(f"Istnieje już {len(existing)} plików, np. {existing[0]}; "
                              "nadpisanie wymaga opcji --overwrite")
    output_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        rows = kept + list(pool.map(lambda photo: convert_photo(photo, output_dir), photos))
    with manifest.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Import własnych zdjęć testowych")
    parser.add_argument("--overwrite", action="store_true", help="nadpisz istniejące pliki")
    parser.add_argument("--new", action="store_true", help="dodaj tylko brakujące zdjęcia")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    try:
        rows = import_photos(SESSIONS, PHOTOS_DIR, OUTPUT_DIR, MANIFEST,
                             args.overwrite, args.workers, args.new)
    except (PhotoImportError, FileExistsError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Zdjęcia: {len(rows)}, sesje: {len({r['session_id'] for r in rows})}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
