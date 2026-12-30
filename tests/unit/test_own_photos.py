"""Testy importu własnych zdjęć (F7-T5)."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageCms

from cardvision.datasets.own_photos import (
    Photo, PhotoImportError, convert_photo, expand_layouts, match_photos)

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "import_photos", REPO_ROOT / "scripts" / "import_photos.py")
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)

SESSIONS = [{"session_id": "S01", "layouts": "U01-U02"}]


def save_heic(path: Path, orientation: int = 1, icc: bytes | None = None,
              color: tuple[int, int, int] = (0, 0, 0)) -> None:
    """Obraz 64x32 z białą lewą połową, z GPS i czasem w EXIF."""
    pixels = np.full((32, 64, 3), color, dtype=np.uint8)
    pixels[:, :32] = 255
    exif = Image.Exif()
    exif[0x0112] = orientation
    exif.get_ifd(0x8769)[0x8827] = 500
    exif.get_ifd(0x8825)[1] = "N"
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {"icc_profile": icc} if icc else {}
    Image.fromarray(pixels).save(path, "HEIF", exif=exif.tobytes(), quality=95, **extra)


def touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def test_expand_layouts():
    assert expand_layouts("DN09-DN11") == ["DN09", "DN10", "DN11"]
    with pytest.raises(PhotoImportError):
        expand_layouts("U01-N03")


def test_photos_are_matched_by_number_in_name(tmp_path):
    for name in ("IMG_10000.HEIC", "IMG_9999.HEIC"):
        touch(tmp_path / "S01" / name)
    photos = match_photos(SESSIONS, tmp_path)
    assert [(p.file_name, p.source.name) for p in photos] == [
        ("S01_U01.jpg", "IMG_9999.HEIC"), ("S01_U02.jpg", "IMG_10000.HEIC")]


def test_all_problems_are_reported(tmp_path):
    touch(tmp_path / "S01" / "IMG_1.HEIC")
    touch(tmp_path / "S01" / "IMG_2.png")
    touch(tmp_path / "S99" / "IMG_1.HEIC")
    sessions = SESSIONS + [{"session_id": "S02", "layouts": "U01-U02"}]
    with pytest.raises(PhotoImportError) as error:
        match_photos(sessions, tmp_path)
    for text in ("S99: katalog", "S02: brak", "S01: 1 zdjęć", "IMG_2.png"):
        assert text in str(error.value)


def test_orientation_is_applied_and_metadata_removed(tmp_path):
    source = tmp_path / "IMG_1.HEIC"
    save_heic(source, orientation=6)
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    row = convert_photo(Photo("S01", "U01", source), tmp_path)

    with Image.open(tmp_path / "S01_U01.jpg") as image:
        assert image.size == (32, 64) == (row["width"], row["height"])
        assert not image.getexif() and "icc_profile" not in image.info
        pixels = np.asarray(image.convert("L"))
    # orientacja 6: lewa strona obrazu trafia na górę
    assert pixels[:24].mean() > 240 and pixels[40:].mean() < 15
    assert row["iso"] == 500
    assert row["source_sha256"] == before == hashlib.sha256(source.read_bytes()).hexdigest()


def test_colors_are_converted_with_profile(tmp_path):
    # profil sRGB nie powinien zmienić barw
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    save_heic(tmp_path / "IMG_1.HEIC", icc=icc, color=(200, 40, 40))
    convert_photo(Photo("S01", "U01", tmp_path / "IMG_1.HEIC"), tmp_path)
    with Image.open(tmp_path / "S01_U01.jpg") as image:
        assert np.allclose(np.asarray(image)[16, 56], (200, 40, 40), atol=6)


@pytest.fixture
def plan(tmp_path):
    for i in (1, 2):
        save_heic(tmp_path / "photos" / "S01" / f"IMG_{i}.HEIC")
    sessions = tmp_path / "sessions.csv"
    sessions.write_text("session_id,layouts\nS01,U01-U02\n", encoding="utf-8")
    return sessions, tmp_path / "photos", tmp_path / "images", tmp_path / "photos.csv"


def test_import_writes_images_and_manifest(plan):
    script.import_photos(*plan)
    with plan[3].open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["file"] for r in rows] == ["S01_U01.jpg", "S01_U02.jpg"]
    assert all((plan[2] / r["file"]).is_file() for r in rows)


def test_existing_files_are_kept_without_overwrite(plan):
    plan[2].mkdir()
    target = plan[2] / "S01_U02.jpg"
    target.write_bytes(b"x")
    with pytest.raises(FileExistsError):
        script.import_photos(*plan)
    assert target.read_bytes() == b"x"
    assert not (plan[2] / "S01_U01.jpg").exists() and not plan[3].exists()
    script.import_photos(*plan, overwrite=True)
    assert target.stat().st_size > 100


def test_wrong_photo_count_writes_nothing(plan):
    (plan[1] / "S01" / "IMG_2.HEIC").unlink()
    with pytest.raises(PhotoImportError):
        script.import_photos(*plan)
    assert not plan[2].exists() and not plan[3].exists()


def test_new_photos_are_added_without_touching_existing(plan):
    script.import_photos(*plan)
    target = plan[2] / "S01_U01.jpg"
    target.write_bytes(b"x")
    before = plan[3].read_text(encoding="utf-8")
    sessions = plan[0].read_text(encoding="utf-8").splitlines()
    fields = dict(zip(sessions[0].split(","), sessions[1].split(",")))
    row = {**fields, "session_id": "S02"}
    plan[0].write_text("\n".join([*sessions, ",".join(row[k] for k in fields)]) + "\n", encoding="utf-8")
    (plan[1] / "S02").mkdir()
    for path in sorted((plan[1] / "S01").iterdir()):
        (plan[1] / "S02" / path.name).write_bytes(path.read_bytes())

    rows = script.import_photos(*plan, only_new=True)
    assert [r["file"] for r in rows] == ["S01_U01.jpg", "S01_U02.jpg", "S02_U01.jpg", "S02_U02.jpg"]
    assert target.read_bytes() == b"x" and plan[3].read_text(encoding="utf-8").startswith(before)
    # drugie wywołanie niczego nie zmienia
    assert len(script.import_photos(*plan, only_new=True)) == 4
