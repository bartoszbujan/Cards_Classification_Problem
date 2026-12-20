"""Pobieranie plików z wydania repozytorium z kontrolą SHA-256: wagi (F6-T9) i dane (F6-T10)."""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


class ReleaseError(RuntimeError):
    """Pliku nie da się pobrać albo ma inną sumę kontrolną niż zapisana w repozytorium."""


@dataclass(frozen=True)
class ReleaseFile:
    path: str      # względem katalogu repozytorium
    url: str
    sha256: str
    size: int


def load_manifest(path: str | Path) -> dict[str, ReleaseFile]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    base = data["base_url"].rstrip("/")
    return {name: ReleaseFile(name, f"{base}/{Path(name).name}", e["sha256"], e["size"])
            for name, e in data["files"].items()}


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(entry: ReleaseFile, root: Path) -> bool:
    """Pobiera brakujący plik; False, gdy poprawny już jest na miejscu.

    Istniejący plik o innej sumie nie jest nadpisywany - to mogą być własne wagi lub dane.
    """
    target = root / entry.path
    if target.exists():
        if sha256(target) == entry.sha256:
            return False
        raise ReleaseError(f"{target} ma inną sumę SHA-256 niż plik z wydania; "
                           "przed pobraniem trzeba go przenieść lub usunąć")
    target.parent.mkdir(parents=True, exist_ok=True)
    # przerwane pobieranie nie może zostawić niepełnego pliku pod docelową nazwą
    part = target.with_name(target.name + ".part")
    try:
        with urlopen(entry.url, timeout=60) as response, part.open("wb") as f:
            shutil.copyfileobj(response, f, 1 << 20)
        if sha256(part) != entry.sha256:
            raise ReleaseError(f"Pobrany plik ma złą sumę SHA-256: {entry.url}")
        part.replace(target)
    except (URLError, TimeoutError, ConnectionError) as e:
        raise ReleaseError(f"Nie udało się pobrać {entry.url}: {e}") from e
    finally:
        part.unlink(missing_ok=True)
    return True
