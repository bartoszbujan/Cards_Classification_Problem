import hashlib
import importlib.util
import sys
import zipfile

import pytest

from cardvision.utils.experiment import REPO_ROOT

ARCHIVE = "poker cards.v3i.yolov8.zip"


def load_script():
    spec = importlib.util.spec_from_file_location(
        "download_data", REPO_ROOT / "scripts" / "download_data.py")
    module = importlib.util.module_from_spec(spec)
    # dataclass szuka modułu w sys.modules
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def setup(tmp_path, monkeypatch):
    """Skrypt z katalogami w tmp_path i wydaniem w katalogu lokalnym zamiast GitHuba."""
    module = load_script()
    release = tmp_path / "wydanie"
    release.mkdir()
    path = release / ARCHIVE.replace(" ", ".")
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("train/images/a.jpg", b"obraz")
    sources = tmp_path / "sources.md"
    sources.write_text(
        "# Źródła danych\n\n## Inny zbiór\n\n- **SHA-256:** `" + "0" * 64 + "`\n\n"
        f"## poker cards\n\n- **Archiwum:** `{ARCHIVE}` ({path.stat().st_size} B)\n"
        f"- **SHA-256:** `{hashlib.sha256(path.read_bytes()).hexdigest()}`\n", encoding="utf-8")
    monkeypatch.setattr(module, "RELEASE_URL", release.as_uri())
    monkeypatch.setattr(module, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(module, "ARCHIVE_DIR", tmp_path / "raw" / "archives")
    monkeypatch.setattr(module, "SOURCES_FILE", sources)
    return module, tmp_path, path


def test_release_source(setup):
    module, root, _ = setup
    before = (root / "sources.md").read_bytes()
    assert module.main(["detection", "--source", "release"]) == 0
    assert (root / "raw" / "public_detection" / "train" / "images" / "a.jpg").read_bytes() == b"obraz"
    assert (root / "raw" / "archives" / ARCHIVE).is_file()
    assert (root / "sources.md").read_bytes() == before


def test_changed_archive_keeps_existing_data(setup, capsys):
    module, root, path = setup
    old = root / "raw" / "public_detection" / "stare.jpg"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"x")
    path.write_bytes(b"inna zawartosc")
    assert module.main(["detection", "--source", "release", "--force"]) == 1
    assert "SHA-256" in capsys.readouterr().err
    assert old.is_file() and not (root / "raw" / "archives" / ARCHIVE).exists()


def test_existing_data_requires_force(setup):
    module, _, _ = setup
    assert module.main(["detection", "--source", "release"]) == 0
    with pytest.raises(SystemExit):
        module.main(["detection", "--source", "release"])
    assert module.main(["detection", "--source", "release", "--force"]) == 0


def test_archive_and_release_exclude_each_other(setup):
    module, _, path = setup
    with pytest.raises(SystemExit):
        module.main(["detection", "--source", "release", "--archive", str(path)])


def test_repo_sources_describe_both_archives():
    module = load_script()
    files = [module.release_file(s) for s in module.SOURCES.values()]
    assert all(len(f.sha256) == 64 and f.size > 0 and " " not in f.url for f in files)


def test_classification_is_not_in_release(setup, capsys):
    module, _, _ = setup
    with pytest.raises(SystemExit):
        module.main(["classification", "--source", "release"])
    assert "kaggle.com" in capsys.readouterr().err


def test_other_version_of_original_archive_is_reported(setup, monkeypatch, capsys):
    module, root, path = setup
    monkeypatch.setattr(module, "REPO_ROOT", root)
    same = root / ARCHIVE
    same.write_bytes(path.read_bytes())
    assert module.main(["detection", "--archive", str(same)]) == 0
    assert "inna wersja" not in capsys.readouterr().err
    with zipfile.ZipFile(same, "a") as zf:
        zf.writestr("nowy.txt", "x")
    assert module.main(["detection", "--archive", str(same), "--force"]) == 0
    assert "inna wersja" in capsys.readouterr().err
