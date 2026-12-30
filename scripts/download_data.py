"""Pobranie i rozpakowanie zbiorów publicznych do ``data/raw/`` (F2-T2, F2-T3).

Zbiory z Kaggle są pobierane przez API (token w ``~/.kaggle/access_token``). Zbiory
z Roboflow wymagają zalogowania, więc archiwum pobieram ręcznie i podaję jego ścieżkę
przez ``--archive`` albo - bez konta - pobieram je z wydania repozytorium opcją
``--source release``; suma musi wtedy zgadzać się z ``sources.md``. W pozostałych
przypadkach skrypt liczy SHA-256 archiwum, ostrzega, gdy jest inna niż zapisana, rozpakowuje je
i zapisuje wpis o pochodzeniu danych w ``data/metadata/sources.md``.

Przykłady::

    python scripts/download_data.py classification
    python scripts/download_data.py detection --source release
    python scripts/download_data.py detection --archive pobrane/poker_cards.zip
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from cardvision.utils.release import ReleaseError, ReleaseFile, fetch, sha256

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
ARCHIVE_DIR = RAW_DIR / "archives"
SOURCES_FILE = REPO_ROOT / "data" / "metadata" / "sources.md"

# osobne wydanie na dane, żeby nie powtarzać archiwów przy każdej wersji systemu
RELEASE_URL = "https://github.com/bartoszbujan/Cards_Classification_Problem/releases/download/data-v1"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


@dataclass(frozen=True)
class Source:
    key: str
    title: str
    author: str
    url: str
    license: str
    target: str
    kaggle_ref: str | None = None
    declared: str = ""
    in_release: bool = True


SOURCES = {
    "classification": Source(
        key="classification",
        title="Cards Image Dataset-Classification",
        author="Gerry (gpiosenka)",
        url="https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification",
        license="CC0: Public Domain",
        target="public_classification",
        kaggle_ref="gpiosenka/cards-image-datasetclassification",
        declared="7624 train / 265 valid / 265 test, 53 klasy, 224×224 JPG",
        # część obrazów ma znaki wodne banków zdjęć, więc zbiór nie jest dalej udostępniany
        in_release=False,
    ),
    "detection": Source(
        key="detection",
        title="poker cards",
        author="roboflow-jvuqo (Roboflow Universe)",
        url="https://universe.roboflow.com/roboflow-jvuqo/poker-cards-fmjio",
        license="CC BY 4.0",
        target="public_detection",
        declared=(
            "wersja 3, eksport YOLOv8; 442 obrazy, 52 klasy, ramki wokół całych kart; "
            "preprocessing: Auto-Orient, Resize Stretch to 640×640; bez augmentacji"
        ),
    ),
}


def release_file(src: Source) -> ReleaseFile:
    """Nazwa, rozmiar i suma archiwum z wpisu zbioru w ``sources.md``."""
    text = SOURCES_FILE.read_text(encoding="utf-8")
    section = text.partition(f"\n## {src.title}\n")[2].partition("\n## ")[0]
    name = re.search(r"\*\*Archiwum:\*\* `([^`]+)` \((\d+) B\)", section)
    digest = re.search(r"\*\*SHA-256:\*\* `([0-9a-f]{64})`", section)
    if not (name and digest):
        raise ReleaseError(f"Brak nazwy lub sumy archiwum {src.title!r} w {SOURCES_FILE}")
    # GitHub zamienia spacje w nazwach plików wydania na kropki
    url = f"{RELEASE_URL}/{name[1].replace(' ', '.')}"
    return ReleaseFile(name[1], url, digest[1], int(name[2]))


def recorded_digest(src: Source) -> str | None:
    try:
        return release_file(src).sha256
    except (OSError, ReleaseError):   # pierwszy import, wpisu jeszcze nie ma
        return None


def download_kaggle(ref: str, dest: Path) -> Path:
    # import dopiero tutaj: pakiet kaggle loguje się już przy imporcie
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    dest.mkdir(parents=True, exist_ok=True)
    api.dataset_download_files(ref, path=str(dest), unzip=False, quiet=False)
    archive = dest / f"{ref.split('/')[-1]}.zip"
    if not archive.exists():
        raise FileNotFoundError(f"Brak pobranego archiwum: {archive}")
    return archive


def is_populated(target: Path) -> bool:
    return target.exists() and any(p.name != ".gitkeep" for p in target.iterdir())


def extract(archive: Path, target: Path) -> None:
    if is_populated(target):
        for p in target.iterdir():
            if p.name == ".gitkeep":
                continue
            shutil.rmtree(p) if p.is_dir() else p.unlink()
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(target)


def summarize(target: Path) -> tuple[int, Counter, Counter]:
    """Liczba plików, liczba obrazów w katalogach najwyższego poziomu, rozszerzenia."""
    files = [p for p in target.rglob("*") if p.is_file() and p.name != ".gitkeep"]
    images_per_top = Counter()
    exts = Counter()
    for p in files:
        ext = p.suffix.lower()
        exts[ext or "(brak)"] += 1
        if ext in IMAGE_EXTS:
            top = p.relative_to(target).parts[0]
            images_per_top[top] += 1
    return len(files), images_per_top, exts


def format_entry(src: Source, archive: Path, digest: str, n_files: int,
                 images: Counter, exts: Counter, how: str) -> str:
    images_txt = ", ".join(f"{k}: {v}" for k, v in sorted(images.items())) or "—"
    exts_txt = ", ".join(f"{k}: {v}" for k, v in exts.most_common())
    return "\n".join([
        f"## {src.title}",
        "",
        f"- **Rola:** {src.key}",
        f"- **Źródło:** {src.url}",
        f"- **Autor:** {src.author}",
        f"- **Licencja:** {src.license}",
        f"- **Sposób pobrania:** {how}",
        f"- **Data pobrania:** {date.today().isoformat()}",
        f"- **Archiwum:** `{archive.name}` ({archive.stat().st_size} B)",
        f"- **SHA-256:** `{digest}`",
        f"- **Katalog:** `data/raw/{src.target}/`",
        f"- **Liczba plików:** {n_files}",
        f"- **Obrazy wg katalogu:** {images_txt}",
        f"- **Rozszerzenia:** {exts_txt}",
        f"- **Deklaracja autora:** {src.declared}",
        "",
    ])


def update_sources(entry: str, title: str) -> None:
    """Zastępuje sekcję danego zbioru w sources.md albo dopisuje nową."""
    header = "# Źródła danych\n\nPlik generowany przez `scripts/download_data.py`.\n\n"
    text = SOURCES_FILE.read_text(encoding="utf-8") if SOURCES_FILE.exists() else header
    sections = text.split("\n## ")
    head, rest = sections[0], sections[1:]
    rest = [s for s in rest if not s.startswith(f"{title}\n")]
    body = "".join(f"\n## {s}" for s in rest)
    new_text = head.rstrip("\n") + "\n" + body.rstrip("\n") + "\n\n" + entry
    SOURCES_FILE.parent.mkdir(parents=True, exist_ok=True)
    SOURCES_FILE.write_text(new_text.replace("\n\n\n", "\n\n"), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    # konsola Windows domyślnie używa cp1250 i psuje polskie znaki
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", choices=sorted(SOURCES))
    parser.add_argument("--archive", type=Path,
                        help="archiwum pobrane ręcznie (wymagane dla zbiorów spoza Kaggle)")
    parser.add_argument("--source", choices=["original", "release"], default="original",
                        help="release: archiwum z wydania repozytorium, bez konta (tylko detection)")
    parser.add_argument("--force", action="store_true",
                        help="rozpakuj ponownie, nawet jeśli katalog docelowy nie jest pusty")
    args = parser.parse_args(argv)

    if args.source == "release" and args.archive is not None:
        parser.error("--archive i --source release wykluczają się.")

    src = SOURCES[args.dataset]
    if args.source == "release" and not src.in_release:
        parser.error(f"Zbioru '{src.key}' nie ma w wydaniu; źródło: {src.url} (bez --source release).")
    target = RAW_DIR / src.target
    if is_populated(target) and not args.force:
        parser.error(f"{target} nie jest pusty. Użyj --force, żeby rozpakować ponownie.")

    if args.source == "release":
        try:
            entry = release_file(src)
            print(f"Wydanie: {entry.url} ({entry.size / 1e6:.0f} MB)")
            fetch(entry, ARCHIVE_DIR)
        except (OSError, ReleaseError) as e:
            print(f"Błąd: {e}", file=sys.stderr)
            return 1
        archive = ARCHIVE_DIR / entry.path
    elif args.archive is not None:
        archive = ARCHIVE_DIR / args.archive.name
        if args.archive.resolve() != archive.resolve():
            ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(args.archive, archive)
        how = "ręcznie (wymaga logowania), archiwum skopiowane do data/raw/archives/"
    elif src.kaggle_ref is not None:
        archive = ARCHIVE_DIR / f"{src.kaggle_ref.split('/')[-1]}.zip"
        if not archive.exists():
            archive = download_kaggle(src.kaggle_ref, ARCHIVE_DIR)
        how = f"API Kaggle, `{src.kaggle_ref}`"
    else:
        parser.error(f"Zbiór '{src.key}' trzeba pobrać ręcznie i podać --archive.")

    digest = sha256(archive)
    if args.source == "original" and (known := recorded_digest(src)) and known != digest:
        print(f"Uwaga: SHA-256 inna niż w {SOURCES_FILE.name} - to inna wersja zbioru niż użyta "
              "w projekcie, wyniki mogą się różnić.", file=sys.stderr)
    extract(archive, target)
    n_files, images, exts = summarize(target)
    # to samo archiwum co w sources.md, więc wpis o oryginalnym pochodzeniu zostaje
    if args.source == "original":
        update_sources(format_entry(src, archive, digest, n_files, images, exts, how), src.title)

    print(f"Archiwum: {archive} ({archive.stat().st_size} B)")
    print(f"SHA-256:  {digest}")
    print(f"Plików:   {n_files}")
    for top, count in sorted(images.items()):
        print(f"  obrazy w {top}/: {count}")
    print(f"Deklaracja autora: {src.declared}")
    if args.source == "release":
        print("Suma zgodna z wpisem w data/metadata/sources.md")
    else:
        print(f"Wpis zapisany w {SOURCES_FILE.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
