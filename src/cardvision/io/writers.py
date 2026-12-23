"""Zapis wyników: obraz z naniesionymi kartami, JSON i CSV (F6-T4)."""

from __future__ import annotations

import csv
import json
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path

import cv2
import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cardvision.labels import card_display
from cardvision.pipeline.result import CardResult, CardStatus, FrameResult

# RGB; kolor ramki i tła podpisu zależnie od oceny rozpoznania
STATUS_COLORS = {
    CardStatus.NOT_ASSESSED: (25, 90, 190),
    CardStatus.CERTAIN: (20, 125, 50),
    CardStatus.UNCERTAIN: (190, 80, 0),
}

CSV_FIELDS = ("source", "card_index", "card", "confidence", "status", "score", "det_confidence",
              "x0", "y0", "x1", "y1", "rectified", "top_k", "warnings")


@lru_cache(maxsize=8)
def _font(size: int) -> ImageFont.FreeTypeFont:
    # czcionka z pakietu matplotlib: ma symbole kolorów kart i jest na każdym systemie
    return ImageFont.truetype(
        str(Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf"), size)


def card_label(card: CardResult) -> str:
    """Podpis karty, np. ``"A♠ 93%"``; niepewna karta ma dwie hipotezy, np. ``"? A♠ / 4♠"``."""
    if card.status is CardStatus.UNCERTAIN:
        return "? " + " / ".join(card_display(name) for name, _ in card.hypotheses)
    return f"{card_display(card.card)} {card.confidence:.0%}"


def draw_result(image: np.ndarray, result: FrameResult) -> np.ndarray:
    """Kopia obrazu BGR z obrysami i podpisami kart.

    Karta wyprostowana ma obrys z narożników, pozostałe - ramkę detektora.
    """
    h, w = image.shape[:2]
    if (w, h) != result.image_size:
        raise ValueError(f"Obraz {w}x{h} nie pasuje do wyniku {result.image_size}")
    canvas = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(canvas)
    line = max(2, round(max(w, h) / 400))
    font = _font(max(12, round(max(w, h) / 45)))
    pad = line

    for card in result.cards:
        x0, y0, x1, y1 = card.bbox
        points = (card.corners if card.corners is not None
                  else np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))
        outline = [tuple(p) for p in points.tolist()]
        draw.line([*outline, outline[0]], fill=STATUS_COLORS[card.status], width=line,
                  joint="curve")

    # podpisy po wszystkich obrysach, żeby sąsiednia karta ich nie przecinała
    for card in result.cards:
        text = card_label(card)
        left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
        box_w, box_h = right - left + 2 * pad, bottom - top + 2 * pad
        # nad kartą, a przy krawędzi dosunięty tak, żeby mieścił się w obrazie
        x = max(0, min(card.bbox[0], w - box_w))
        y = max(0, min(card.bbox[1] - box_h, h - box_h))
        draw.rectangle((x, y, x + box_w, y + box_h), fill=STATUS_COLORS[card.status])
        draw.text((x + pad - left, y + pad - top), text, font=font, fill=(255, 255, 255))
    return cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR)


def write_image(path: str | Path, image: np.ndarray) -> Path:
    """Zapisuje obraz BGR; format wynika z rozszerzenia."""
    path = Path(path)
    try:
        ok, buf = cv2.imencode(path.suffix, image)
    except cv2.error as e:
        raise ValueError(f"Nieobsługiwany format obrazu: {path}") from e
    if not ok:
        raise OSError(f"Nie udało się zakodować obrazu {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    # cv2.imwrite nie obsługuje na Windowsie ścieżek ze znakami spoza ASCII
    buf.tofile(path)
    return path


def write_json(path: str | Path, results: Iterable[FrameResult]) -> Path:
    """Pełne wyniki jako lista obrazów, także tych bez kart."""
    path = Path(path)
    text = json.dumps([r.to_dict() for r in results], ensure_ascii=False, indent=2,
                      allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def write_csv(path: str | Path, results: Iterable[FrameResult]) -> Path:
    """Jeden wiersz na kartę; obraz bez kart nie ma wiersza (jest w JSON).

    Niepewna karta ma pustą kolumnę ``card``, a hipotezy w ``top_k``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # utf-8-sig: bez BOM Excel źle odczytuje polskie znaki
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, CSV_FIELDS)
        writer.writeheader()
        for result in results:
            for i, card in enumerate(result.cards):
                x0, y0, x1, y1 = (round(v, 1) for v in card.bbox)
                writer.writerow({
                    "source": result.source, "card_index": i, "card": card.recognized,
                    "confidence": round(card.confidence, 4), "status": card.status.value,
                    "score": None if card.score is None else round(card.score, 4),
                    "det_confidence": round(card.det_confidence, 4),
                    "x0": x0, "y0": y0, "x1": x1, "y1": y1, "rectified": card.rectified,
                    "top_k": " ".join(f"{name}:{prob:.4f}" for name, prob in card.top_k),
                    "warnings": "; ".join(card.warnings),
                })
    return path
