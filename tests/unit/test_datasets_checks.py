import csv

import numpy as np
import pytest
from PIL import Image

from cardvision import labels
from cardvision.datasets import checks
from cardvision.datasets.index import ImageRecord, index_classification


def _save(path, seed=0, size=(40, 56)):
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    Image.fromarray(rng.integers(0, 256, (*size[::-1], 3), dtype=np.uint8)).save(path)


@pytest.fixture
def tiny_dataset(tmp_path):
    """Miniaturowy zbiór w układzie <podział>/<klasa>/<obraz> z jokerem i duplikatem."""
    _save(tmp_path / "train/ace of spades/001.jpg", seed=1)
    _save(tmp_path / "train/ace of spades/002.jpg", seed=2)
    _save(tmp_path / "train/joker/001.jpg", seed=3)
    _save(tmp_path / "test/ace of spades/001.jpg", seed=1)  # kopia train/.../001
    (tmp_path / "valid").mkdir()
    return tmp_path


def test_index_classification_reads_split_and_label(tiny_dataset):
    records = index_classification(tiny_dataset)
    assert [r.rel for r in records] == [
        "test/ace of spades/001.jpg",
        "train/ace of spades/001.jpg",
        "train/ace of spades/002.jpg",
        "train/joker/001.jpg",
    ]
    assert records[0].split == "test"
    assert records[3].label == "joker"


def test_index_classification_fails_on_empty_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        index_classification(tmp_path)


def test_map_labels_separates_joker():
    mapping, nonstandard = checks.map_labels(["ace of spades", "joker", "joker", "jack  of clubs"])
    assert mapping == {"ace of spades": "AS", "jack  of clubs": "JC"}
    assert nonstandard == {"joker": 2}


def test_class_counts_reports_missing_classes():
    records = [ImageRecord("a.jpg", "train", "ace of spades"),
               ImageRecord("b.jpg", "train", "ace of spades")]
    result = checks.class_counts(records, {"ace of spades": "AS"})
    assert result["train"]["counts"]["AS"] == 2
    assert len(result["train"]["missing"]) == labels.NUM_CLASSES - 1
    assert result["train"]["max"] == 2 and result["train"]["min"] == 0


def test_scan_image_reports_corrupt_file(tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"to nie jest obraz")
    info = checks.scan_image(bad)
    assert info.error is not None


def test_exact_duplicates_and_size_summary(tiny_dataset):
    records = index_classification(tiny_dataset)
    infos = [checks.scan_image(tiny_dataset / r.rel) for r in records]
    groups = checks.exact_duplicates(infos)
    assert len(groups) == 1
    assert {records[i].rel for i in groups[0]} == {
        "test/ace of spades/001.jpg", "train/ace of spades/001.jpg"}

    summary = checks.size_summary(infos, min_side=50)
    assert summary["corrupt"] == 0
    assert summary["sizes"] == {"40x56": 4}
    assert summary["below_min_side"] == 4


def test_near_duplicate_stats_counts_cross_split_pairs():
    splits = ["train", "train", "test", "valid"]
    pairs = [(0, 1, 0), (1, 2, 3), (0, 3, 8)]
    stats = checks.near_duplicate_stats(pairs, splits, [0, 4, 8], ("train", "valid", "test"))
    assert stats["0"]["pairs_by_split"] == {"train": 1}
    assert stats["4"]["pairs_by_split"] == {"train": 1, "train×test": 1}
    assert stats["4"]["largest_group"] == 3
    assert stats["8"]["pairs_by_split"]["train×valid"] == 1
    assert stats["8"]["images_in_pairs"] == 4


def test_check_classification_csv_finds_inconsistencies(tiny_dataset):
    rows = [
        ("train/ace of spades/001.jpg", "ace of spades", "train"),
        ("train/ace of spades/002.jpg", "king of spades", "train"),  # inna etykieta
        ("train/ace of spades/999.jpg", "ace of spades", "train"),   # brak na dysku
        ("test/ace of spades/001.jpg", "ace of spades", "valid"),    # inny podział
    ]
    with (tiny_dataset / "cards.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class index", "filepaths", "labels", "card type", "data set"])
        for path, label, split in rows:
            w.writerow([0, path, label, "x", split])

    result = checks.check_classification_csv(tiny_dataset, index_classification(tiny_dataset))
    assert result["missing_on_disk"] == ["train/ace of spades/999.jpg"]
    assert result["missing_in_csv"] == ["train/joker/001.jpg"]
    assert result["label_mismatch"] == ["train/ace of spades/002.jpg"]
    assert result["split_mismatch"] == ["test/ace of spades/001.jpg"]


def test_filename_patterns_masks_digits():
    patterns = checks.filename_patterns(["a/001.jpg", "b/002.jpg", "c/x_1.rf.9fa0.jpg"])
    assert patterns == {"#.jpg": 2, "x_#.rf.<hash>.jpg": 1}
