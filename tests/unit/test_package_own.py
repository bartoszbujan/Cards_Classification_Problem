"""Testy paczki własnego zbioru (F7-T11)."""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "package_own_dataset", REPO_ROOT / "scripts" / "package_own_dataset.py")
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)


@pytest.fixture
def data(tmp_path):
    metadata, own = tmp_path / "metadata", tmp_path / "own"
    tables = {
        "photos.csv": ["file,session_id", "S01_U01.jpg,S01", "S06_U01.jpg,S06"],
        "annotations.csv": ["file,card", "S01_U01.jpg,AS", "S06_U01.jpg,AS"],
        "crops.csv": ["file,photo", "S01/U01_AS.png,S01_U01.jpg", "S06/U01_AS.png,S06_U01.jpg"],
        "sessions.csv": ["session_id,split", "S01,test", "S06,test"]}
    metadata.mkdir()
    for name, lines in tables.items():
        (metadata / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    for session in ("S01", "S06"):
        for folder in ("images", "labels", f"crops/{session}"):
            (own / folder).mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (8, 8)).save(own / "images" / f"{session}_U01.jpg")
        Image.new("RGB", (8, 8)).save(own / "crops" / session / "U01_AS.png")
        (own / "labels" / f"{session}_U01.txt").write_text("0 0.5 0.5 1 1\n")
    (own / "data.yaml").write_text("nc: 52\n")
    # oryginał z telefonu nie może trafić do paczki
    (own / "photos").mkdir()
    (own / "photos" / "IMG_1.HEIC").touch()
    return metadata, own


def test_package_has_no_excluded_photos(data, tmp_path):
    script.write_archive(script.collect(*data), tmp_path / "a.zip")
    with zipfile.ZipFile(tmp_path / "a.zip") as archive:
        assert set(archive.namelist()) == {
            "README.md", "data.yaml", "images/S01_U01.jpg", "labels/S01_U01.txt",
            "crops/S01/U01_AS.png", "crops/S06/U01_AS.png",
            "metadata/annotations.csv", "metadata/crops.csv", "metadata/sessions.csv"}
        assert b"S06" not in archive.read("metadata/annotations.csv")
        assert "1 zdjęć" in archive.read("README.md").decode("utf-8")


def test_same_data_give_the_same_archive(data, tmp_path):
    for name in ("a.zip", "b.zip"):
        script.write_archive(script.collect(*data), tmp_path / name)
    assert (tmp_path / "a.zip").read_bytes() == (tmp_path / "b.zip").read_bytes()


def test_photo_with_exif_is_rejected(data):
    exif = Image.Exif()
    exif[0x0110] = "telefon"
    Image.new("RGB", (8, 8)).save(data[1] / "images" / "S01_U01.jpg", exif=exif)
    with pytest.raises(ValueError, match="metadane"):
        script.collect(*data)


def test_missing_file_is_reported(data):
    (data[1] / "labels" / "S01_U01.txt").unlink()
    with pytest.raises(FileNotFoundError, match="labels/S01_U01.txt"):
        script.collect(*data)
