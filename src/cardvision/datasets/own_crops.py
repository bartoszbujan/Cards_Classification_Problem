"""Wyprostowane wycinki kart z własnych zdjęć, z opisem warunków (F7-T8)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from cardvision.datasets.annotations import CardAnnotation, card_pose, visible_fractions
from cardvision.datasets.own_index import OwnPhoto
from cardvision.geometry.rectify import RectifyConfig, warp_card
from cardvision.preprocessing.quality import QualityConfig, assess

FIELDS = ["file", "photo", "session_id", "layout_id", "card", "visible", "view_angle",
          "sharpness", "brightness", "warnings"]


def crop_name(photo: OwnPhoto, card: str) -> str:
    # karta występuje w układzie tylko raz, więc nazwa jest jednoznaczna
    return f"{photo.session_id}/{photo.layout_id}_{card}.png"


def make_crops(photo: OwnPhoto, image: np.ndarray, cards: Sequence[CardAnnotation],
               size: tuple[int, int] = RectifyConfig.size,
               quality: QualityConfig | None = None) -> list[tuple[dict, np.ndarray]]:
    """Wiersz opisu i wycinek każdej karty ze zdjęcia.

    Wycinki powstają z ręcznie zaznaczonych narożników, żeby wynik klasyfikatora nie zależał
    od błędów detekcji. Nieostre i ciemne są tylko oznaczane: ich pominięcie zawyżyłoby
    wynik w trudnych warunkach.
    """
    height, width = image.shape[:2]
    if (width, height) != photo.size:
        raise ValueError(f"{photo.file}: rozmiar {width}x{height}, na liście {photo.size}")
    out = []
    for a, visible in zip(cards, visible_fractions(cards), strict=True):
        crop, _ = warp_card(image, a.points, size)
        report = assess(crop, quality)
        pose = card_pose(a.points, photo.size, photo.focal, photo.card_size)
        out.append(({
            "file": crop_name(photo, a.card), "photo": photo.file,
            "session_id": photo.session_id, "layout_id": photo.layout_id, "card": a.card,
            "visible": f"{visible:.3f}", "view_angle": f"{pose.view_angle:.1f}",
            "sharpness": f"{report.sharpness:.4f}", "brightness": f"{report.brightness:.1f}",
            "warnings": "; ".join(report.warnings)}, crop))
    return out
