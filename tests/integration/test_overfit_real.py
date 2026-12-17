"""Test przeuczenia na 10 prawdziwych obrazach (F4-T7): ResNet18 na GPU, bez augmentacji.

Pomijany, gdy brak zbioru publicznego lub GPU - wtedy wystarcza wersja jednostkowa
na danych syntetycznych (tests/unit/test_train.py).
"""

from pathlib import Path

import pytest
import torch
from torch.utils.data import DataLoader, Subset

from cardvision.classification.dataset import CardDataset
from cardvision.classification.models import build_model
from cardvision.classification.train import fit

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLIT = REPO_ROOT / "data" / "splits" / "classification_v1.json"

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="brak GPU"),
    pytest.mark.skipif(not SPLIT.is_file(), reason="brak pliku podziału"),
]


def test_resnet18_overfits_ten_real_images(tmp_path):
    try:
        ds = CardDataset(SPLIT, "train")
    except FileNotFoundError:
        pytest.skip("brak obrazów zbioru publicznego")
    # po jednym obrazie z 10 różnych klas
    first_of_class = {}
    for i, label in enumerate(ds.labels):
        first_of_class.setdefault(label, i)
    subset = Subset(ds, list(first_of_class.values())[:10])
    loader = DataLoader(subset, batch_size=10)

    torch.manual_seed(0)
    model = build_model({"name": "resnet18", "pretrained": True})
    cfg = {"input": {"target": "card"},
           "training": {"epochs": 30, "num_workers": 0, "label_smoothing": 0.0,
                        "optimizer": {"name": "adamw", "lr": 1e-3}, "scheduler": {"name": "none"},
                        "early_stopping": {"patience": 100}}}
    summary = fit(model, loader, loader, cfg, tmp_path, torch.device("cuda"))
    assert summary["val_acc"] == 1.0
    assert summary["val_loss"] < 0.1
