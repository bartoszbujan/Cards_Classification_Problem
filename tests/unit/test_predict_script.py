import importlib.util
import json

import numpy as np
import pytest

from cardvision.io.writers import write_image
from cardvision.pipeline.result import CardResult, FrameResult
from cardvision.utils.experiment import REPO_ROOT


class FakePipeline:
    def process(self, image, source=None):
        h, w = image.shape[:2]
        card = CardResult((1, 1, 20, 30), 0.9, (("AS", 0.75),), rectified=False)
        return FrameResult((w, h), [card], {"detekcja": 1.0}, source=source)


@pytest.fixture
def predict(monkeypatch):
    spec = importlib.util.spec_from_file_location("predict", REPO_ROOT / "scripts" / "predict.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "build_pipeline", lambda config: FakePipeline())
    return module


@pytest.fixture
def photos(tmp_path):
    for name in ("a.png", "b.png", "pod/a.png"):
        write_image(tmp_path / "in" / name, np.full((40, 40, 3), 99, np.uint8))
    return tmp_path / "in"


def test_single_file(predict, photos, tmp_path, capsys):
    out = tmp_path / "wyjście"
    assert predict.main(["--input", str(photos / "a.png"), "--output", str(out)]) == 0
    text = capsys.readouterr().out
    assert "AS" in text and "75.0%" in text and "detekcja 1.0" in text
    assert (out / "images" / "a.png").is_file() and (out / "results.csv").is_file()


def test_uncertain_card_shows_two_hypotheses(predict):
    card = CardResult((1, 1, 20, 30), 0.9, (("6D", 0.53), ("9D", 0.31), ("8D", 0.1)),
                      rectified=True, status="niepewna", score=0.22)
    text = predict.describe(FrameResult((40, 40), [card], source="a.png"))
    assert "6D 53.0% / 9D 31.0%" in text and "8D" not in text


def test_image_warning_is_printed(predict):
    text = predict.describe(FrameResult((40, 40), source="a.png", warnings=["nie wykryto kart"]))
    assert "a.png: kart 0 (nie wykryto kart)" in text


def test_directory_keeps_structure(predict, photos, tmp_path):
    out = tmp_path / "out"
    assert predict.main(["--input", str(photos), "--recursive", "--output", str(out)]) == 0
    data = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert [d["source"] for d in data] == ["a.png", "b.png", "pod/a.png"]
    assert (out / "images" / "pod" / "a.png").is_file()


def test_corrupted_file_is_skipped(predict, photos, tmp_path):
    (photos / "b.png").write_bytes(b"to nie obraz")
    out = tmp_path / "out"
    assert predict.main(["--input", str(photos), "--output", str(out)]) == 0
    assert len(json.loads((out / "results.json").read_text(encoding="utf-8"))) == 1
    assert predict.main(["--input", str(photos / "b.png"), "--output", str(out)]) == 1


def test_readable_errors(predict, photos, tmp_path, capsys):
    out = ["--output", str(tmp_path / "out")]
    assert predict.main(["--input", str(tmp_path / "brak.jpg"), *out]) == 2
    assert predict.main(["--input", str(photos), "--config", "brak.yaml", *out]) == 2
    assert capsys.readouterr().err.count("Błąd:") == 2


def test_input_is_never_overwritten(predict, tmp_path):
    path = write_image(tmp_path / "images" / "a.png", np.full((40, 40, 3), 99, np.uint8))
    before = path.read_bytes()
    assert predict.main(["--input", str(path), "--output", str(tmp_path)]) == 2
    assert path.read_bytes() == before
