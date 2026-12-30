"""Zbiór wycinków kart do treningu klasyfikatora, czytany wyłącznie z pliku podziału."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from cardvision.io.image_source import read_image
from cardvision.labels import card_to_index, index_to_rank_suit_indices
from cardvision.preprocessing.basic import bgr_to_rgb, letterbox, normalize, resize
from cardvision.utils.experiment import REPO_ROOT

# rank i suit osobno - wariant B w E3 (dwa niezależne modele 13 i 4 klas)
TARGETS = ("card", "rank_suit", "rank", "suit")
RESIZE_MODES = ("resize", "letterbox")
NORMALIZATIONS = ("imagenet", "unit")


def load_split(split_file: str | Path, split: str) -> tuple[Path, list[dict]]:
    """Katalog obrazów i wpisy ``{file, label, group}`` wskazanego podziału."""
    split_file = Path(split_file)
    with open(split_file, encoding="utf-8") as f:
        data = json.load(f)
    splits = data.get("splits", {})
    if split not in splits:
        raise ValueError(f"Brak podziału {split!r} w {split_file}; dostępne: {sorted(splits)}")
    root = Path(data["root"])
    # ścieżki względne w plikach podziałów liczone są od katalogu głównego repozytorium
    return (root if root.is_absolute() else REPO_ROOT / root), splits[split]


class CardDataset(Dataset):
    """Obrazy kart z jednego podziału jako tensory ``[3, H, W]`` i etykiety.

    Cel (``target``): indeks karty 0-51, para (figura, kolor) albo samo jedno z nich.

    Zbiór publiczny ma karty rozciągnięte przez autora do kwadratu, dlatego domyślnie
    obraz jest rozciągany do ``size`` (``resize``) - przywraca to proporcję karty
    ~1:1,4 i daje wejście podobne do wycinków z prostowania perspektywy (F3).
    ``transform`` dostaje obraz RGB uint8 po zmianie rozmiaru (augmentacja, F4-T2).
    Przy ``fixed_transform`` losowanie zależy tylko od numeru obrazu, więc zbiór walidacyjny
    jest taki sam w każdej epoce i dla każdego ziarna treningu (E5).
    """

    def __init__(
        self,
        split_file: str | Path,
        split: str,
        target: str = "card",
        size: tuple[int, int] = (160, 224),
        resize_mode: str = "resize",
        normalization: str = "imagenet",
        transform: Callable[[np.ndarray], np.ndarray] | None = None,
        root: str | Path | None = None,
        fixed_transform: bool = False,
    ):
        if target not in TARGETS:
            raise ValueError(f"Nieznany cel {target!r}; dozwolone: {TARGETS}")
        if resize_mode not in RESIZE_MODES:
            raise ValueError(f"Nieznany tryb {resize_mode!r}; dozwolone: {RESIZE_MODES}")
        if normalization not in NORMALIZATIONS:
            raise ValueError(f"Nieznana normalizacja {normalization!r}; dozwolone: {NORMALIZATIONS}")

        split_root, entries = load_split(split_file, split)
        self.root = Path(root) if root is not None else split_root
        self.split = split
        self.target = target
        self.size = (int(size[0]), int(size[1]))
        self.resize_mode = resize_mode
        self.normalization = normalization
        self.transform = transform
        self.fixed_transform = fixed_transform

        self.files = [self.root / e["file"] for e in entries]
        self.cards = [e["label"] for e in entries]
        # błędna etykieta lub brak pliku ma wyjść od razu, a nie w połowie epoki
        self.labels = [card_to_index(card) for card in self.cards]
        missing = [str(p) for p in self.files if not p.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Brak {len(missing)} plików podziału {split!r}, np. {missing[0]}"
            )

    def __len__(self) -> int:
        return len(self.files)

    def load_image(self, index: int) -> np.ndarray:
        """Obraz RGB uint8 po zmianie rozmiaru, przed augmentacją i normalizacją."""
        image = read_image(self.files[index])
        if self.resize_mode == "resize":
            image, _ = resize(image, self.size)
        else:
            image, _ = letterbox(image, self.size)
        return bgr_to_rgb(image)

    def __getitem__(self, index: int):
        image = self.load_image(index)
        if self.transform is not None:
            if self.fixed_transform:
                self.transform.set_seed(index)
            image = self.transform(image)
        x = torch.from_numpy(normalize(image, self.normalization).transpose(2, 0, 1).copy())

        label = self.labels[index]
        if self.target == "card":
            return x, label
        rank, suit = index_to_rank_suit_indices(label)
        if self.target == "rank":
            return x, rank
        if self.target == "suit":
            return x, suit
        return x, (rank, suit)
