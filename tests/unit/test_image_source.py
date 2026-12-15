import logging
from pathlib import Path

import cv2
import numpy as np
import pytest

from cardvision.io.image_source import (
    DirectorySource,
    FileSource,
    ImageReadError,
    open_source,
    read_image,
)


def _write(path: Path, w: int = 40, h: int = 30, value: int = 0) -> np.ndarray:
    """Zapis przez imencode, żeby ścieżki z polskimi znakami działały też w testach."""
    image = np.full((h, w, 3), value, dtype=np.uint8)
    image[0, 0] = (255, 0, 0)    # niebieski piksel - sprawdza kolejność kanałów BGR
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, image)
    assert ok
    buf.tofile(path)
    return image


def test_file_source_returns_bgr_and_meta(tmp_path):
    expected = _write(tmp_path / "a.png", w=40, h=30)
    items = list(FileSource(tmp_path / "a.png"))
    assert len(items) == 1
    image, meta = items[0]
    assert image.dtype == np.uint8 and image.shape == (30, 40, 3)
    np.testing.assert_array_equal(image, expected)
    assert (meta.index, meta.width, meta.height) == (0, 40, 30)
    assert meta.path == tmp_path / "a.png"


def test_file_and_directory_share_interface(tmp_path):
    _write(tmp_path / "a.png")
    from_file = list(FileSource(tmp_path / "a.png"))
    from_dir = list(DirectorySource(tmp_path))
    assert len(from_file) == len(from_dir) == 1
    np.testing.assert_array_equal(from_file[0][0], from_dir[0][0])
    assert from_file[0][1] == from_dir[0][1]


def test_directory_order_is_sorted_and_skips_other_files(tmp_path):
    for name in ("c.jpg", "a.png", "B.JPEG"):
        _write(tmp_path / name)
    (tmp_path / "notes.txt").write_text("x")
    source = DirectorySource(tmp_path)
    assert [p.name for p in source.paths] == ["B.JPEG", "a.png", "c.jpg"]
    assert len(source) == 3
    assert [m.index for _, m in source] == [0, 1, 2]


def test_directory_recursive(tmp_path):
    _write(tmp_path / "a.png")
    _write(tmp_path / "sub" / "b.png")
    assert len(DirectorySource(tmp_path)) == 1
    assert [p.name for p in DirectorySource(tmp_path, recursive=True).paths] == ["a.png", "b.png"]


def test_non_ascii_path(tmp_path):
    path = tmp_path / "zdjęcia_żółte" / "karta_ą.png"
    _write(path, w=12, h=7)
    image, meta = next(iter(open_source(path)))
    assert image.shape == (7, 12, 3)
    assert len(open_source(path.parent)) == 1


def test_open_source_picks_type(tmp_path):
    _write(tmp_path / "a.png")
    assert isinstance(open_source(tmp_path / "a.png"), FileSource)
    assert isinstance(open_source(tmp_path), DirectorySource)


def test_missing_file_and_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        FileSource(tmp_path / "brak.png")
    with pytest.raises(FileNotFoundError):
        DirectorySource(tmp_path / "brak")
    with pytest.raises(FileNotFoundError):
        open_source(tmp_path / "brak.png")


def test_empty_directory(tmp_path):
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(FileNotFoundError, match="Brak obrazów"):
        DirectorySource(tmp_path)


def test_unsupported_extension(tmp_path):
    path = tmp_path / "a.gif"
    path.write_bytes(b"GIF89a")
    with pytest.raises(ValueError, match="rozszerzenie"):
        FileSource(path)


@pytest.mark.parametrize("content", [b"", b"to nie jest obraz"])
def test_corrupted_image_raises_by_default(tmp_path, content):
    path = tmp_path / "zly.jpg"
    path.write_bytes(content)
    with pytest.raises(ImageReadError, match="zly.jpg"):
        read_image(path)
    with pytest.raises(ImageReadError):
        list(FileSource(path))


def test_corrupted_image_skipped_with_warning(tmp_path, caplog):
    _write(tmp_path / "a.png")
    (tmp_path / "b.jpg").write_bytes(b"uszkodzony")
    _write(tmp_path / "c.png")
    with caplog.at_level(logging.WARNING):
        items = list(DirectorySource(tmp_path, on_error="skip"))
    assert [m.path.name for _, m in items] == ["a.png", "c.png"]
    assert [m.index for _, m in items] == [0, 1]
    assert "b.jpg" in caplog.text


def test_invalid_on_error(tmp_path):
    _write(tmp_path / "a.png")
    with pytest.raises(ValueError, match="on_error"):
        FileSource(tmp_path / "a.png", on_error="ignore")
