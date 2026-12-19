"""Przykłady negatywne: przedmioty i wzory podobne do kart (po analizie błędów F5-T8).

Detektor uczony na scenach, w których każdy jasny prostokąt był kartą, zaznaczał wizytówki,
pudełka i pola wzorzystego papieru. Przedmioty są rysowane proceduralnie albo wycinane ze
zdjęć teł. Nie ma wśród nich symboli kolorów ani motywów przypominających rewers - rewers
ma być wykrywany, a odrzucany dopiero po klasyfikacji (scenariusz P7).
"""

from __future__ import annotations

import string

import cv2
import numpy as np

DISTRACTOR_KINDS = ("paper", "business_card", "box", "pattern", "photo")
# bez rombu i serca - to symbole z kart
MOTIFS = ("square", "circle", "triangle", "cross", "snowflake")
LONG_SIDE = 280   # jak wysokość wycinka karty

Color = tuple[int, int, int]


def _light(rng: np.random.Generator) -> Color:
    base = int(rng.integers(195, 256))
    return tuple(int(np.clip(base + d, 0, 255)) for d in rng.integers(-15, 6, 3))


def _vivid(rng: np.random.Generator) -> Color:
    # czerwień i czerń częściej niż inne barwy, bo to kolory symboli na kartach
    u = rng.random()
    if u < 0.35:
        hsv = (int(rng.integers(-6, 7)) % 180, int(rng.integers(170, 256)), int(rng.integers(120, 236)))
    elif u < 0.6:
        hsv = (0, 0, int(rng.integers(10, 70)))
    else:
        hsv = (int(rng.integers(0, 180)), int(rng.integers(100, 256)), int(rng.integers(50, 220)))
    return tuple(int(v) for v in cv2.cvtColor(np.array([[hsv]], np.uint8), cv2.COLOR_HSV2BGR)[0, 0])


def draw_motif(img: np.ndarray, kind: str, center: tuple[float, float], radius: float, color: Color) -> None:
    x, y = round(center[0]), round(center[1])
    r = max(2, round(radius))
    thick = max(1, r // 4)
    if kind == "square":
        cv2.rectangle(img, (x - r, y - r), (x + r, y + r), color, -1)
    elif kind == "circle":
        cv2.circle(img, (x, y), r, color, -1, cv2.LINE_AA)
    elif kind == "triangle":
        cv2.fillPoly(img, [np.array([[x, y - r], [x + r, y + r], [x - r, y + r]])], color, cv2.LINE_AA)
    elif kind in ("cross", "snowflake"):
        for a in np.arange(0, np.pi, np.pi / (2 if kind == "cross" else 4)):
            d = np.array([np.cos(a), np.sin(a)]) * r
            cv2.line(img, (round(x - d[0]), round(y - d[1])), (round(x + d[0]), round(y + d[1])),
                     color, thick, cv2.LINE_AA)
    else:
        raise ValueError(f"Nieznany motyw: {kind}")


def pattern_image(rng: np.random.Generator, width: int, height: int, cell: float) -> np.ndarray:
    """Pasy z powtarzającym się motywem - wzór papieru ozdobnego albo tkaniny."""
    img = np.empty((height, width, 3), np.uint8)
    bands = []
    for _ in range(int(rng.integers(1, 4))):
        light, vivid = _light(rng), _vivid(rng)
        if rng.random() < 0.3:
            light, vivid = vivid, light
        bands.append((light, vivid, str(rng.choice(MOTIFS)), rng.uniform(1.0, 2.5), rng.uniform(0.2, 0.42)))
    line = _vivid(rng)
    x, i = 0.0, 0
    while x < width:
        bg, fg, motif, aspect, radius = bands[i % len(bands)]
        band = cell * aspect
        cv2.rectangle(img, (round(x), 0), (round(x + band), height), bg, -1)
        for y in np.arange(cell / 2, height + cell, cell):
            draw_motif(img, motif, (x + band / 2, y), radius * cell, fg)
        if len(bands) > 1:
            cv2.line(img, (round(x), 0), (round(x), height), line, max(1, round(cell / 15)))
        x += band
        i += 1
    return img


def _text(rng: np.random.Generator, n: int) -> str:
    return "".join(rng.choice(list(string.ascii_letters + "   "), n))


def _text_lines(img: np.ndarray, rng: np.random.Generator, y0: float, y1: float, color: Color) -> None:
    h, w = img.shape[:2]
    scale = rng.uniform(0.25, 0.5)
    step = 30 * scale * rng.uniform(1.0, 1.8)
    for y in np.arange(y0 * h + step, y1 * h, step):
        cv2.putText(img, _text(rng, int(rng.integers(5, max(6, round(w / (18 * scale)))))),
                    (round(0.08 * w), round(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def distractor_image(rng: np.random.Generator, aspect: float, kind: str | None = None,
                     photo: np.ndarray | None = None) -> tuple[np.ndarray, str]:
    """Obraz przedmiotu BGR (wyższy niż szerszy) i jego rodzaj; ``photo`` wymagane dla ``photo``."""
    if kind is None:
        kind = str(rng.choice([k for k in DISTRACTOR_KINDS if k != "photo" or photo is not None]))
    h, w = LONG_SIDE, max(8, round(LONG_SIDE / aspect))
    img = np.full((h, w, 3), _light(rng), np.uint8)
    if kind == "paper":
        if rng.random() < 0.8:   # reszta to pusta kartka
            _text_lines(img, rng, 0.05, rng.uniform(0.3, 0.95), _vivid(rng))
    elif kind == "business_card":
        color = _vivid(rng)
        cv2.putText(img, _text(rng, 6).strip() or "Abc", (round(0.1 * w), round(rng.uniform(0.2, 0.8) * h)),
                    cv2.FONT_HERSHEY_DUPLEX, rng.uniform(0.7, 1.4), color, 2, cv2.LINE_AA)
        if rng.random() < 0.5:
            draw_motif(img, str(rng.choice(MOTIFS)), (rng.uniform(0.2, 0.8) * w, rng.uniform(0.1, 0.9) * h),
                       rng.uniform(0.05, 0.15) * w, color)
        if rng.random() < 0.5:
            _text_lines(img, rng, 0.8, 0.97, color)
        img = cv2.rotate(img, cv2.ROTATE_180) if rng.random() < 0.5 else img
    elif kind == "box":
        border = round(rng.uniform(0.0, 0.12) * w)
        cv2.rectangle(img, (border, border), (w - border, h - border), _vivid(rng), -1)
        y0, y1 = sorted(rng.uniform(0.1, 0.9, 2))
        cv2.rectangle(img, (2 * border, round(y0 * h)), (w - 2 * border, round(y1 * h)), _light(rng), -1)
        draw_motif(img, str(rng.choice(MOTIFS)), (w / 2, (y0 + y1) / 2 * h), rng.uniform(0.1, 0.25) * w, _vivid(rng))
        cv2.putText(img, _text(rng, 8), (round(0.12 * w), round(rng.uniform(0.1, 0.95) * h)),
                    cv2.FONT_HERSHEY_DUPLEX, rng.uniform(0.6, 1.1), _vivid(rng), 2, cv2.LINE_AA)
    elif kind == "pattern":
        img = pattern_image(rng, w, h, rng.uniform(0.2, 0.6) * w)
    elif kind == "photo":
        if photo is None:
            raise ValueError("Rodzaj 'photo' wymaga zdjęcia")
        border = round(rng.uniform(0.0, 0.1) * w)   # biała ramka jak na odbitce
        iw, ih = w - 2 * border, h - 2 * border
        img[border:border + ih, border:border + iw] = cv2.resize(photo, (iw, ih), interpolation=cv2.INTER_AREA)
    else:
        raise ValueError(f"Nieznany rodzaj przedmiotu: {kind}")
    # nierówne oświetlenie i ziarno: idealnie gładki rysunek odróżniałby się od zdjęć kart
    # samą fakturą, a detektor ma się uczyć treści
    ramp = np.linspace(rng.uniform(0.8, 1.0), 1.0, h, dtype=np.float32)[:, None, None]
    noise = rng.normal(0, rng.uniform(1, 5), (h, w, 1)).astype(np.float32)
    out = cv2.GaussianBlur(img.astype(np.float32) * ramp + noise, (0, 0), rng.uniform(0.3, 1.0))
    return out.clip(0, 255).astype(np.uint8), kind
