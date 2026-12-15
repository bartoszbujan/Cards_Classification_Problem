"""Wspólne źródło obrazów: pojedynczy plik albo katalog."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from cardvision.datasets.index import IMAGE_EXTS

log = logging.getLogger(__name__)

ON_ERROR = ("raise", "skip")


class ImageReadError(RuntimeError):
    """Plik istnieje, ale nie da się go zdekodować jako obrazu."""


@dataclass(frozen=True)
class ImageMeta:
    path: Path
    index: int    # numer obrazu w źródle, od 0
    width: int
    height: int


def read_image(path: str | Path) -> np.ndarray:
    """Wczytuje obraz jako BGR uint8.

    cv2.imread na Windowsie nie obsługuje ścieżek ze znakami spoza ASCII i zwraca
    wtedy None bez komunikatu, dlatego bajty czytane są przez NumPy.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Brak pliku: {path}")
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise ImageReadError(f"Nie udało się odczytać obrazu: {path}")
    return image


def _check_ext(path: Path) -> None:
    if path.suffix.lower() not in IMAGE_EXTS:
        raise ValueError(
            f"Nieobsługiwane rozszerzenie {path.suffix!r} ({path}); "
            f"dozwolone: {', '.join(sorted(IMAGE_EXTS))}"
        )


class ImageSource(ABC):
    """Iterator par (obraz BGR, metadane), niezależny od pochodzenia obrazów."""

    def __init__(self, on_error: str = "raise"):
        if on_error not in ON_ERROR:
            raise ValueError(f"on_error musi być jednym z {ON_ERROR}, podano {on_error!r}")
        self.on_error = on_error

    @property
    @abstractmethod
    def paths(self) -> list[Path]:
        """Ścieżki obrazów w kolejności zwracania."""

    def __len__(self) -> int:
        return len(self.paths)

    def __iter__(self) -> Iterator[tuple[np.ndarray, ImageMeta]]:
        index = 0
        for path in self.paths:
            try:
                image = read_image(path)
            except ImageReadError:
                if self.on_error == "raise":
                    raise
                log.warning("Pominięto uszkodzony obraz: %s", path)
                continue
            h, w = image.shape[:2]
            yield image, ImageMeta(path, index, w, h)
            index += 1


class FileSource(ImageSource):
    def __init__(self, path: str | Path, on_error: str = "raise"):
        super().__init__(on_error)
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Brak pliku: {path}")
        _check_ext(path)
        self._paths = [path]

    @property
    def paths(self) -> list[Path]:
        return list(self._paths)


class DirectorySource(ImageSource):
    def __init__(self, path: str | Path, recursive: bool = False, on_error: str = "raise"):
        super().__init__(on_error)
        root = Path(path)
        if not root.is_dir():
            raise FileNotFoundError(f"Brak katalogu: {root}")
        found = root.rglob("*") if recursive else root.iterdir()
        # sortowanie po ścieżce daje tę samą kolejność na każdym systemie
        self._paths = sorted(
            (p for p in found if p.is_file() and p.suffix.lower() in IMAGE_EXTS),
            key=lambda p: p.relative_to(root).as_posix(),
        )
        if not self._paths:
            raise FileNotFoundError(f"Brak obrazów w {root}")

    @property
    def paths(self) -> list[Path]:
        return list(self._paths)


def open_source(path: str | Path, recursive: bool = False, on_error: str = "raise") -> ImageSource:
    """Źródło dla pliku albo katalogu, zależnie od tego, czym jest ``path``."""
    path = Path(path)
    if path.is_dir():
        return DirectorySource(path, recursive=recursive, on_error=on_error)
    return FileSource(path, on_error=on_error)
