"""Import własnych zdjęć: przypisanie do sesji i układów, konwersja HEIC do JPG (F7-T5)."""

from __future__ import annotations

import hashlib
import io
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageCms, ImageOps
from pillow_heif import register_heif_opener

from cardvision.preprocessing.quality import sharpness

register_heif_opener()

PHOTO_EXTS = {".heic"}

_EXIF_IFD = 0x8769
_ISO, _EXPOSURE, _FOCAL, _FOCAL_35MM = 0x8827, 0x829A, 0x920A, 0xA405


class PhotoImportError(ValueError):
    """Zdjęcia nie zgadzają się z planem sesji."""


@dataclass(frozen=True)
class Photo:
    session_id: str
    layout_id: str
    source: Path

    @property
    def file_name(self) -> str:
        return f"{self.session_id}_{self.layout_id}.jpg"


def expand_layouts(layout_range: str) -> list[str]:
    """Rozwija zapis z sessions.csv, np. ``U01-U06``."""
    match = re.fullmatch(r"([A-Z]+)(\d+)-\1(\d+)", layout_range)
    if not match:
        raise PhotoImportError(f"Niepoprawny zakres układów: {layout_range!r}")
    prefix, first, last = match.groups()
    return [f"{prefix}{i:0{len(first)}d}" for i in range(int(first), int(last) + 1)]


def _photo_number(path: Path) -> int:
    match = re.search(r"(\d+)$", path.stem)
    if not match:
        raise PhotoImportError(f"Brak numeru w nazwie zdjęcia: {path}")
    return int(match.group(1))


def match_photos(sessions: Sequence[Mapping[str, str]], photos_dir: Path) -> list[Photo]:
    """Łączy zdjęcia z układami według numeru w nazwie pliku.

    Czas z EXIF się nie nadaje: dwa zdjęcia S12 powstały w odwrotnej kolejności
    i mają zamienione nazwy (F7-T4). Zgłaszane są od razu wszystkie niezgodności.
    """
    problems = []
    photos = []
    known = {s["session_id"] for s in sessions}
    present = {p.name for p in photos_dir.iterdir() if p.is_dir()}
    problems += [f"{name}: katalog spoza sessions.csv" for name in sorted(present - known)]

    for session in sessions:
        session_id = session["session_id"]
        if session_id not in present:
            problems.append(f"{session_id}: brak katalogu")
            continue
        layouts = expand_layouts(session["layouts"])
        files = [p for p in (photos_dir / session_id).iterdir() if p.is_file()]
        other = sorted(p.name for p in files if p.suffix.lower() not in PHOTO_EXTS)
        if other:
            problems.append(f"{session_id}: nieobsługiwane pliki: {', '.join(other)}")
        files = sorted((p for p in files if p.suffix.lower() in PHOTO_EXTS), key=_photo_number)
        if len(files) != len(layouts):
            problems.append(f"{session_id}: {len(files)} zdjęć, w planie {len(layouts)}")
            continue
        photos += [Photo(session_id, layout, path)
                   for layout, path in zip(layouts, files, strict=True)]
    if problems:
        raise PhotoImportError("\n".join(problems))
    return photos


def _to_srgb(image: Image.Image, icc: bytes | None) -> Image.Image:
    # iPhone zapisuje kolory w Display P3, a OpenCV pomija profil
    if not icc:
        return image.convert("RGB")
    return ImageCms.profileToProfile(image, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                     ImageCms.createProfile("sRGB"), outputMode="RGB")


def _number(value) -> float | str:
    return "" if value is None else round(float(value), 5)


def convert_photo(photo: Photo, output_dir: Path, quality: int = 95) -> dict:
    """Zapisuje zdjęcie jako JPG bez EXIF (więc i bez GPS) i zwraca wiersz do photos.csv."""
    raw = photo.source.read_bytes()
    with Image.open(io.BytesIO(raw)) as opened:
        exif = opened.getexif().get_ifd(_EXIF_IFD)
        icc = opened.info.get("icc_profile")
        image = _to_srgb(ImageOps.exif_transpose(opened), icc)
    # nowy obraz z samych pikseli, żeby żadne metadane nie przeszły do pliku
    pixels = np.asarray(image)
    Image.fromarray(pixels).save(output_dir / photo.file_name, "JPEG", quality=quality,
                                 subsampling=0)
    return {
        "file": photo.file_name,
        "session_id": photo.session_id,
        "layout_id": photo.layout_id,
        "source": photo.source.name,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "width": image.width,
        "height": image.height,
        "iso": exif.get(_ISO, ""),
        "exposure_s": _number(exif.get(_EXPOSURE)),
        "focal_mm": _number(exif.get(_FOCAL)),
        "focal_35mm": exif.get(_FOCAL_35MM, ""),
        "sharpness": round(sharpness(cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)), 5),
    }
