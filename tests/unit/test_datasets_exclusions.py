import pytest

from cardvision.datasets.index import ImageRecord, apply_exclusions, load_exclusions

HEADER = "dataset,file,reason,comment\n"


def _write(tmp_path, body):
    path = tmp_path / "exclusions.csv"
    path.write_text(HEADER + body, encoding="utf-8")
    return path


def test_load_exclusions_filters_by_dataset(tmp_path):
    path = _write(tmp_path, "classification,train/joker/1.jpg,joker,\n"
                            "detection,train/images/a.jpg,label_error,ramka\n")
    assert load_exclusions(path, "classification") == {"train/joker/1.jpg": "joker"}


def test_load_exclusions_rejects_repeated_file(tmp_path):
    path = _write(tmp_path, "classification,a.jpg,joker,\nclassification,a.jpg,joker,\n")
    with pytest.raises(ValueError):
        load_exclusions(path, "classification")


def test_load_exclusions_rejects_wrong_header(tmp_path):
    path = tmp_path / "exclusions.csv"
    path.write_text("file,reason\na.jpg,joker\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_exclusions(path, "classification")


def test_apply_exclusions():
    records = [ImageRecord("a.jpg", "train", "x"), ImageRecord("b.jpg", "train", "y")]
    assert apply_exclusions(records, {"a.jpg": "joker"}) == records[1:]


def test_apply_exclusions_unknown_file():
    with pytest.raises(ValueError):
        apply_exclusions([ImageRecord("a.jpg", "train", "x")], {"zly.jpg": "joker"})
