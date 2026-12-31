"""Poprawa zdjęcia przed detekcją: CLAHE i balans bieli (E10a, F10-T7)."""

from __future__ import annotations

import cv2
import numpy as np


def clahe(image: np.ndarray, clip_limit: float = 2.0, grid: int = 8) -> np.ndarray:
    """Lokalne wyrównanie kontrastu tylko w kanale jasności, żeby nie zmieniać barw znaków."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(clip_limit, (grid, grid)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def white_balance(image: np.ndarray, percentile: float = 95.0) -> np.ndarray:
    """Najjaśniejsze piksele zostają uznane za białe.

    Zwykłe założenie szarego świata zawodzi na ciemnym stole; karty są najjaśniejsze i białe.
    """
    white = np.array([np.percentile(image[::8, ::8, c], percentile) for c in range(3)])
    gain = white.max() / np.maximum(white, 1.0)
    return np.clip(image * gain, 0, 255).round().astype(np.uint8)


ENHANCEMENTS = {"clahe": clahe, "white_balance": white_balance}
