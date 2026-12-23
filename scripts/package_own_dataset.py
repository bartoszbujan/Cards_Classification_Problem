"""Paczka własnego zbioru do udostępnienia (F7-T11).

Zdjęcia z sesji S06 są pominięte, bo ich tłem jest cudza grafika; zostają z niej tylko wycinki
kart. Archiwum ma układ katalogu ``data/own/``, więc można je tam rozpakować.

    python scripts/package_own_dataset.py
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import zipfile
from pathlib import Path

from PIL import Image

from cardvision.utils.release import sha256

REPO_ROOT = Path(__file__).resolve().parents[1]
METADATA = REPO_ROOT / "data" / "metadata"
OWN = REPO_ROOT / "data" / "own"
OUTPUT = REPO_ROOT / "data" / "interim" / "releases" / "own-cards-v1.zip"

EXCLUDED_SESSIONS = ("S06",)
# stała data wpisów, żeby te same dane dawały archiwum o tej samej sumie
TIMESTAMP = (2026, 12, 22, 0, 0, 0)

README = """# Własny zbiór zdjęć kart do gry, wersja 1

Zdjęcia dwóch talii (Bicycle, Piatnik) wykonane telefonem na potrzeby pracy inżynierskiej
„Zastosowanie narzędzi sztucznej inteligencji do klasyfikacji kart do gry”.
Repozytorium: https://github.com/bartoszbujan/Cards_Classification_Problem

- `images/` - {photos} zdjęć JPG, bez metadanych aparatu
- `labels/`, `data.yaml` - ramki całych kart w formacie YOLO, 52 klasy ({cards} kart)
- `crops/` - {crops} wyprostowanych wycinków kart 160x224
- `metadata/annotations.csv` - narożniki kart w pikselach (lewy górny, prawy górny, prawy dolny,
  lewy dolny), karty od spodu do wierzchu; `approx` to numery narożników zasłoniętych
- `metadata/crops.csv` - karta, widoczna część, kąt, ostrość i jasność każdego wycinka
- `metadata/sessions.csv` - warunki sesji; `split`: test albo tune (dostrajanie)

Zdjęć z sesji {excluded} nie ma w zbiorze, bo ich tłem jest grafika chroniona prawem autorskim.
Są z niej tylko wycinki kart.

## Licencja

Zdjęcia i anotacje: Creative Commons Uznanie autorstwa 4.0 (CC BY 4.0),
https://creativecommons.org/licenses/by/4.0/deed.pl, autor: Bartosz Bujanowicz.
Licencja nie obejmuje wzorów kart ani znaków towarowych Bicycle i Piatnik, które należą do ich
właścicieli.
"""


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def to_csv(rows: list[dict[str, str]]) -> bytes:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode("utf-8")


def check_no_metadata(path: Path) -> None:
    with Image.open(path) as image:
        extra = {"exif", "xmp", "icc_profile", "comment"} & set(image.info)
        if extra or len(image.getexif()):
            raise ValueError(f"{path.name} zawiera metadane: {sorted(extra) or 'EXIF'}")


def collect(metadata: Path, own: Path) -> dict[str, Path | bytes]:
    """Zawartość archiwum: nazwa pliku i jego źródło (ścieżka albo gotowa treść)."""
    all_photos = read_rows(metadata / "photos.csv")
    # wersja 1 nie obejmuje sesji pod kątem, dodanych później (F7-T13)
    sessions = [s for s in read_rows(metadata / "sessions.csv") if s["split"] in ("test", "tune")]
    all_photos = [p for p in all_photos if p["session_id"] in {s["session_id"] for s in sessions}]
    photos = [p for p in all_photos if p["session_id"] not in EXCLUDED_SESSIONS]
    names = {p["file"] for p in photos}
    released = {p["file"] for p in all_photos}
    crops = [c for c in read_rows(metadata / "crops.csv") if c["photo"] in released]
    annotations = [a for a in read_rows(metadata / "annotations.csv") if a["file"] in names]

    files: dict[str, Path | bytes] = {}
    for name in names:
        check_no_metadata(own / "images" / name)
        files[f"images/{name}"] = own / "images" / name
        label = f"labels/{Path(name).stem}.txt"
        files[label] = own / label
    for crop in crops:
        files[f"crops/{crop['file']}"] = own / "crops" / crop["file"]
    missing = [name for name, source in files.items() if not source.is_file()]
    if missing:
        raise FileNotFoundError(f"Brak {len(missing)} plików, np. {missing[0]}")
    files["data.yaml"] = (own / "data.yaml").read_bytes().replace(b"\r\n", b"\n")
    files["metadata/annotations.csv"] = to_csv(annotations)
    files["metadata/crops.csv"] = to_csv(crops)
    files["metadata/sessions.csv"] = to_csv(sessions)
    files["README.md"] = README.format(photos=len(photos), cards=len(annotations), crops=len(crops),
                                       excluded=", ".join(EXCLUDED_SESSIONS)).encode("utf-8")
    return files


def write_archive(files: dict[str, Path | bytes], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # bez kompresji: JPG i PNG już są skompresowane
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for name in sorted(files):
            source = files[name]
            data = source if isinstance(source, bytes) else source.read_bytes()
            archive.writestr(zipfile.ZipInfo(name, TIMESTAMP), data)


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    files = collect(METADATA, OWN)
    write_archive(files, args.output)
    print(f"{args.output}: {len(files)} plików, {args.output.stat().st_size} B")
    print(f"SHA-256: {sha256(args.output)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
