import numpy as np
import pytest
from PIL import Image

from cardvision.datasets import checks
from cardvision.datasets.index import Box, DetectionRecord, index_detection, read_yolo_labels


def _img(path, size=(100, 50)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((size[1], size[0], 3), np.uint8)).save(path)


@pytest.fixture
def yolo_dataset(tmp_path):
    _img(tmp_path / "train/images/a.jpg")
    (tmp_path / "train/labels").mkdir(parents=True)
    (tmp_path / "train/labels/a.txt").write_text("3 0.5 0.5 0.2 0.4\nzepsuty wiersz\n")
    _img(tmp_path / "train/images/b.jpg")  # bez anotacji
    (tmp_path / "train/labels/sierota.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    _img(tmp_path / "test/images/c.jpg")
    (tmp_path / "test/labels").mkdir(parents=True)
    (tmp_path / "test/labels/c.txt").write_text("")
    return tmp_path


def test_index_detection_pairs_images_with_labels(yolo_dataset):
    records, orphans = index_detection(yolo_dataset)
    by_rel = {r.rel: r for r in records}
    assert set(by_rel) == {"train/images/a.jpg", "train/images/b.jpg", "test/images/c.jpg"}
    assert by_rel["train/images/a.jpg"].boxes == (Box(3, 0.5, 0.5, 0.2, 0.4),)
    assert by_rel["train/images/a.jpg"].bad_lines == ("zepsuty wiersz",)
    assert by_rel["train/images/b.jpg"].label_rel is None
    assert orphans == ["train/labels/sierota.txt"]


def test_read_yolo_labels_rejects_wrong_column_count(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("1 0.5 0.5 0.1\n2 0.5 0.5 0.1 0.1 0.9\n")
    boxes, bad = read_yolo_labels(p)
    assert boxes == () and len(bad) == 2


def _rec(*boxes, label_rel="l.txt"):
    return DetectionRecord("img.jpg", "train", label_rel, tuple(boxes))


def test_check_boxes_finds_each_problem():
    info = checks.ImageInfo(width=200, height=100)
    records = [
        _rec(Box(0, 0.5, 0.5, 0.2, 0.4)),                     # poprawna
        _rec(Box(99, 0.5, 0.5, 0.2, 0.4)),                    # nieznana klasa
        _rec(Box(1, 0.95, 0.5, 0.2, 0.4)),                    # wychodzi za prawą krawędź
        _rec(Box(1, 0.5, 0.5, 0.0, 0.4)),                     # zerowa szerokość
        _rec(Box(1, 0.5, 0.5, 0.01, 0.01)),                   # za mała
        _rec(Box(2, 0.5, 0.5, 0.2, 0.4), Box(2, 0.5, 0.5, 0.2, 0.39)),  # zdublowana
        _rec(label_rel=None),                                 # brak pliku anotacji
        _rec(),                                               # pusty plik anotacji
    ]
    result = checks.check_boxes(records, [info] * len(records), n_classes=52,
                                min_area=0.001, iou_duplicate=0.9)
    assert result["problem_counts"] == {
        "duplicate_box": 1, "empty_label_file": 1, "missing_label_file": 1,
        "non_positive_size": 1, "out_of_frame": 1, "too_small": 1, "unknown_class": 1,
    }
    assert result["boxes_per_image"] == {0: 2, 1: 5, 2: 1}


def test_check_boxes_measures_aspect_in_pixels():
    # ramka 0,2 x 0,4 na obrazie 200x100 px to 40x40 px, czyli proporcja 1
    info = checks.ImageInfo(width=200, height=100)
    result = checks.check_boxes([_rec(Box(0, 0.5, 0.5, 0.2, 0.4))], [info], 52, 0.001, 0.9)
    assert result["aspect_h_over_w_px"]["median"] == pytest.approx(1.0)


def test_capture_sessions_splits_on_time_gap():
    names = [
        "IMG_20220316_134551_jpg.rf.aa.jpg",
        "IMG_20220316_134554_jpg.rf.bb.jpg",   # 3 s później - ta sama seria
        "IMG_20220316_140000_jpg.rf.cc.jpg",   # po przerwie - nowa seria
        "bez_czasu.jpg",
    ]
    assert checks.capture_sessions(names, max_gap_s=60) == [0, 0, 1, None]


def test_session_stats_counts_sessions_across_splits():
    stats = checks.session_stats([0, 0, 1, 1, None], ["train", "test", "train", "train", "valid"])
    assert stats["sessions"] == 2
    assert stats["sessions_across_splits"] == 1
    assert stats["images_in_mixed_sessions"] == 2
    assert stats["mixed_split_combinations"] == {"test+train": 1}


def test_source_name_strips_roboflow_suffix():
    assert checks.source_name("IMG_1_jpg.rf.2934cd.jpg") == "IMG_1"
    assert checks.source_name("zwykla_nazwa.jpg") == "zwykla_nazwa.jpg"
