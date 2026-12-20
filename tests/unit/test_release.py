import hashlib
import importlib.util
import json

import pytest

from cardvision.config import load_config
from cardvision.utils.experiment import REPO_ROOT
from cardvision.utils.release import ReleaseError, fetch, load_manifest

DATA = b"wagi modelu"
NAME = "models/classifier/m.pt"


@pytest.fixture
def script():
    spec = importlib.util.spec_from_file_location(
        "download_models", REPO_ROOT / "scripts" / "download_models.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_release(tmp_path, names=(NAME,), digest=None):
    """Wydanie w katalogu lokalnym - test nie potrzebuje sieci."""
    release = tmp_path / "wydanie"
    release.mkdir()
    for name in names:
        (release / name.split("/")[-1]).write_bytes(DATA)
    digest = digest or hashlib.sha256(DATA).hexdigest()
    manifest = tmp_path / "weights.json"
    manifest.write_text(json.dumps({
        "base_url": release.as_uri(),
        "files": {n: {"sha256": digest, "size": len(DATA)} for n in names}}), encoding="utf-8")
    return manifest


def test_download_then_skip(tmp_path):
    entry = load_manifest(make_release(tmp_path))[NAME]
    root = tmp_path / "repo"
    assert fetch(entry, root) is True
    assert (root / NAME).read_bytes() == DATA
    assert fetch(entry, root) is False


def test_wrong_checksum_leaves_no_file(tmp_path):
    entry = load_manifest(make_release(tmp_path, digest="0" * 64))[NAME]
    with pytest.raises(ReleaseError, match="SHA-256"):
        fetch(entry, tmp_path / "repo")
    assert list((tmp_path / "repo" / "models" / "classifier").iterdir()) == []


def test_missing_release_file(tmp_path):
    entry = load_manifest(make_release(tmp_path))[NAME]
    (tmp_path / "wydanie" / "m.pt").unlink()
    with pytest.raises(ReleaseError, match="pobrać"):
        fetch(entry, tmp_path / "repo")


def test_own_weights_are_not_overwritten(tmp_path):
    entry = load_manifest(make_release(tmp_path))[NAME]
    own = tmp_path / "repo" / NAME
    own.parent.mkdir(parents=True)
    own.write_bytes(b"inne")
    with pytest.raises(ReleaseError, match="inną sumę"):
        fetch(entry, tmp_path / "repo")
    assert own.read_bytes() == b"inne"


def test_default_config_weights_are_in_manifest(script):
    required = script.required_weights(load_config("configs/pipeline/default.yaml"))
    assert len(required) == 2
    assert set(required) <= set(load_manifest(REPO_ROOT / "models" / "weights.json"))


def test_script(script, tmp_path, capsys):
    required = script.required_weights(load_config("configs/pipeline/default.yaml"))
    manifest = make_release(tmp_path, required)
    root = tmp_path / "repo"
    assert script.main(["--manifest", str(manifest)], root) == 0
    assert all((root / name).is_file() for name in required)
    assert script.main(["--manifest", str(make_empty(tmp_path))], root) == 1
    assert "Brak models/" in capsys.readouterr().err


def make_empty(tmp_path):
    path = tmp_path / "puste.json"
    path.write_text('{"base_url": "x", "files": {}}', encoding="utf-8")
    return path
