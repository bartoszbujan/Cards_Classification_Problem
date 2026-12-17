import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from cardvision.classification.dataset import CardDataset, load_split
from cardvision.labels import card_to_index, index_to_rank_suit_indices
from cardvision.preprocessing.basic import IMAGENET_MEAN, IMAGENET_STD
from cardvision.utils.experiment import REPO_ROOT

CARDS = ["2C", "AS", "10H", "QD", "7S"]


def _write(path: Path, value: int, size: int = 224) -> None:
    image = np.full((size, size, 3), value, dtype=np.uint8)
    image[0, 0] = (255, 0, 0)    # niebieski w BGR - sprawdza konwersję do RGB
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", image)
    assert ok
    buf.tofile(path)


def _split_file(tmp_path: Path, cards=CARDS, root: str | None = None) -> Path:
    images = tmp_path / "obrazy źródłowe"   # polskie znaki jak w ścieżce projektu
    entries = []
    for i, card in enumerate(cards):
        rel = f"train/{card}/{i}.png"
        _write(images / rel, value=10 * i)
        entries.append({"file": rel, "label": card, "group": i})
    data = {"root": root or str(images), "splits": {"train": entries, "val": entries[:2]}}
    path = tmp_path / "split.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_card_target_shape_and_labels(tmp_path):
    ds = CardDataset(_split_file(tmp_path), "train")
    assert len(ds) == len(CARDS)
    assert ds.labels == [card_to_index(c) for c in CARDS]
    x, y = ds[1]
    assert x.shape == (3, 224, 160) and x.dtype == torch.float32
    assert y == card_to_index("AS")


def test_rank_suit_target(tmp_path):
    ds = CardDataset(_split_file(tmp_path), "train", target="rank_suit")
    for i, card in enumerate(CARDS):
        assert ds[i][1] == index_to_rank_suit_indices(card_to_index(card))


def test_rank_and_suit_targets(tmp_path):
    split = _split_file(tmp_path)
    ranks = CardDataset(split, "train", target="rank")
    suits = CardDataset(split, "train", target="suit")
    for i, card in enumerate(CARDS):
        rank, suit = index_to_rank_suit_indices(card_to_index(card))
        assert ranks[i][1] == rank and suits[i][1] == suit


def test_unit_normalization_and_rgb(tmp_path):
    ds = CardDataset(_split_file(tmp_path), "train", normalization="unit")
    x, _ = ds[1]   # tło o wartości 10
    assert torch.allclose(x[:, 100, 80], torch.full((3,), 10 / 255))
    # piksel (0, 0) był niebieski w BGR, więc w RGB maksimum ma ostatni kanał
    assert x[:, 0, 0].argmax().item() == 2


def test_imagenet_normalization(tmp_path):
    ds = CardDataset(_split_file(tmp_path), "train")
    x, _ = ds[2]   # tło o wartości 20
    expected = (20 / 255 - torch.tensor(IMAGENET_MEAN)) / torch.tensor(IMAGENET_STD)
    assert torch.allclose(x[:, 100, 80], expected.float(), atol=1e-6)


def test_letterbox_mode_pads(tmp_path):
    ds = CardDataset(_split_file(tmp_path), "train", resize_mode="letterbox",
                     normalization="unit")
    x, _ = ds[0]   # kwadrat w 160x224 - margines u góry i u dołu
    assert x.shape == (3, 224, 160)
    assert torch.allclose(x[:, 2, 80], torch.full((3,), 114 / 255))


def test_custom_size(tmp_path):
    ds = CardDataset(_split_file(tmp_path), "train", size=(91, 128))
    assert ds[0][0].shape == (3, 128, 91)


def test_transform_applied_before_normalization(tmp_path):
    calls = []

    def invert(image):
        calls.append((image.dtype, image.shape))
        return 255 - image

    ds = CardDataset(_split_file(tmp_path), "train", normalization="unit", transform=invert)
    x, _ = ds[0]   # tło 0 -> 255
    assert calls == [(np.uint8, (224, 160, 3))]
    assert torch.allclose(x[:, 100, 80], torch.ones(3))


def test_dataloader_batches(tmp_path):
    loader = DataLoader(CardDataset(_split_file(tmp_path), "train"), batch_size=4)
    x, y = next(iter(loader))
    assert x.shape == (4, 3, 224, 160)
    assert y.tolist() == [card_to_index(c) for c in CARDS[:4]]

    loader = DataLoader(CardDataset(_split_file(tmp_path), "train", target="rank_suit"),
                        batch_size=4)
    _, (ranks, suits) = next(iter(loader))
    assert ranks.shape == suits.shape == (4,)


def test_relative_root_from_repo(tmp_path):
    split_root, entries = load_split(_split_file(tmp_path, root="data/raw/x"), "val")
    assert split_root == REPO_ROOT / "data/raw/x"
    assert len(entries) == 2


def test_root_override(tmp_path):
    split = _split_file(tmp_path, root="nie/istnieje")
    ds = CardDataset(split, "train", root=tmp_path / "obrazy źródłowe")
    assert len(ds) == len(CARDS)


def test_errors(tmp_path):
    split = _split_file(tmp_path)
    with pytest.raises(ValueError, match="test"):
        CardDataset(split, "test")
    with pytest.raises(ValueError):
        CardDataset(split, "train", target="color")
    with pytest.raises(ValueError):
        CardDataset(split, "train", resize_mode="crop")
    with pytest.raises(ValueError):
        CardDataset(split, "train", normalization="none")

    (tmp_path / "obrazy źródłowe" / "train" / "AS" / "1.png").unlink()
    with pytest.raises(FileNotFoundError, match="1 plików"):
        CardDataset(split, "train")


def test_bad_label(tmp_path):
    with pytest.raises(ValueError, match="joker"):
        CardDataset(_split_file(tmp_path, cards=["2C", "joker"]), "train")
