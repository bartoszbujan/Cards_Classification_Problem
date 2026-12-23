"""Ręczna anotacja kart na własnych zdjęciach: narożniki, ramki i kąt widzenia (F7-T7)."""

from __future__ import annotations

import csv
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from cardvision.geometry.corners import order_corners
from cardvision.labels import card_to_index

# nominalne wymiary kart w mm (docs/DATASET.md)
DECK_SIZES = {"Bicycle": (63.0, 88.0), "Piatnik": (57.0, 89.0)}
FULL_FRAME_DIAGONAL = 43.27   # mm, do przeliczenia ogniskowej 35 mm na piksele

FIELDS = ["file", "order", "card", "x1", "y1", "x2", "y2", "x3", "y3", "x4", "y4", "approx"]


@dataclass(frozen=True)
class CardAnnotation:
    """Karta na zdjęciu; narożniki w pikselach: lewy górny, prawy górny, prawy dolny, lewy dolny."""

    card: str
    corners: tuple[tuple[float, float], ...]
    approx: tuple[int, ...] = ()   # numery (1-4) narożników zaznaczonych w przybliżeniu

    def __post_init__(self):
        card_to_index(self.card)
        if len(self.corners) != 4:
            raise ValueError(f"{self.card}: oczekiwano 4 narożników, jest {len(self.corners)}")
        if not set(self.approx) <= {1, 2, 3, 4}:
            raise ValueError(f"{self.card}: niepoprawne numery narożników {self.approx}")

    @property
    def points(self) -> np.ndarray:
        return np.array(self.corners, np.float64)

    def rotated(self) -> CardAnnotation:
        """Ten sam czworokąt z numeracją narożników przesuniętą o jeden."""
        return replace(self, corners=self.corners[1:] + self.corners[:1],
                       approx=tuple(sorted((i - 2) % 4 + 1 for i in self.approx)))


@dataclass(frozen=True)
class CardPose:
    camera_tilt: float   # stopnie: płaszczyzna karty względem płaszczyzny matrycy
    view_angle: float    # stopnie: prosta aparat-karta względem prostopadłej do karty
    error: float         # błąd odwzorowania narożników jako ułamek średniego boku


def focal_pixels(focal_35mm: float, width: int, height: int) -> float:
    return focal_35mm * float(np.hypot(width, height)) / FULL_FRAME_DIAGONAL


def card_pose(corners, image_size: tuple[int, int], focal: float,
              card_size: tuple[float, float]) -> CardPose:
    """Ustawienie karty względem aparatu bez zniekształceń i ze środkiem optycznym w środku kadru."""
    pts = np.asarray(corners, np.float64).reshape(4, 2)
    w, h = card_size
    model = np.array([[-w, -h, 0], [w, -h, 0], [w, h, 0], [-w, h, 0]], np.float64) / 2
    camera = np.array([[focal, 0, image_size[0] / 2], [0, focal, image_size[1] / 2], [0, 0, 1]])
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(model, pts, camera, None, flags=cv2.SOLVEPNP_IPPE)
    side = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1).mean()

    best = None
    for rvec, tvec in zip(rvecs, tvecs, strict=True):
        rvec, tvec = cv2.solvePnPRefineLM(model, pts, camera, None, rvec, tvec)
        projected = cv2.projectPoints(model, rvec, tvec, camera, None)[0].reshape(4, 2)
        error = float(np.sqrt(((projected - pts) ** 2).sum(axis=1).mean()) / side)
        if best is None or error < best[0]:
            best = error, rvec, tvec.ravel()
    error, rvec, tvec = best
    normal = cv2.Rodrigues(rvec)[0][:, 2]

    def angle(cosine: float) -> float:
        return float(np.degrees(np.arccos(np.clip(abs(cosine), 0, 1))))

    return CardPose(angle(normal[2]), angle(normal @ tvec / np.linalg.norm(tvec)), error)


def make_annotation(card: str, clicks: Sequence[tuple[float, float]], approx: Sequence[bool],
                    image_size: tuple[int, int], focal: float,
                    card_size: tuple[float, float]) -> CardAnnotation:
    """Porządkuje narożniki kliknięte w dowolnej kolejności.

    ``order_corners`` uznaje krótszy bok na zdjęciu za krótszy bok karty, co zawodzi przy
    dużym kącie. Dlatego sprawdzane są oba ustawienia i zostaje to, które lepiej pasuje
    do wymiarów karty i ogniskowej.
    """
    ordered = order_corners(clicks)
    if not cv2.isContourConvex(ordered.astype(np.float32).reshape(-1, 1, 2)):
        raise ValueError("Narożniki nie tworzą czworokąta wypukłego")
    ordered = min((ordered, np.roll(ordered, -1, axis=0)),
                  key=lambda c: card_pose(c, image_size, focal, card_size).error)
    source = np.asarray(clicks, np.float64)
    marked = [approx[int(np.linalg.norm(source - p, axis=1).argmin())] for p in ordered]
    return CardAnnotation(card, tuple((round(float(x), 1), round(float(y), 1)) for x, y in ordered),
                          tuple(i for i, m in enumerate(marked, start=1) if m))


def middle_corner(points) -> int:
    """Z trzech narożników ten, który sąsiaduje z oboma pozostałymi (naprzeciw przekątnej)."""
    p = np.asarray(points, np.float64)
    return int(np.argmax([np.linalg.norm(p[(i + 1) % 3] - p[(i + 2) % 3]) for i in range(3)]))


def guide_lines(points) -> list[tuple[np.ndarray, np.ndarray]]:
    """Proste (punkt, kierunek) pomagające znaleźć zasłonięty narożnik.

    Dwa narożniki: ich krawędź i prostopadłe na jej końcach. Trzy: obie krawędzie oraz
    równoległe do nich, przecinające się w przybliżeniu w czwartym narożniku (dokładnie
    tylko przy ujęciu z góry, bo perspektywa zbiega krawędzie).
    """
    p = np.asarray(points, np.float64).reshape(-1, 2)
    if len(p) == 2:
        edge = p[1] - p[0]
        normal = np.array([-edge[1], edge[0]])
        lines = [(p[0], edge), (p[0], normal), (p[1], normal)]
    elif len(p) == 3:
        m = middle_corner(p)
        a, b = p[(m + 1) % 3], p[(m + 2) % 3]
        lines = [(p[m], a - p[m]), (p[m], b - p[m]), (a, b - p[m]), (b, a - p[m])]
    else:
        return []
    return [(point, d / np.linalg.norm(d)) for point, d in lines if np.linalg.norm(d) > 0]


def bounding_box(annotation: CardAnnotation, width: int, height: int) -> np.ndarray:
    """Ramka całej karty, także zasłoniętej części, obcięta do kadru: x0, y0, x1, y1."""
    pts = annotation.points
    return np.clip([*pts.min(axis=0), *pts.max(axis=0)], 0, [width, height, width, height])


def visible_fractions(cards: Sequence[CardAnnotation], size: int = 1000) -> list[float]:
    """Niezasłonięta część każdej karty; karty podane od spodu do wierzchu."""
    if not cards:
        return []
    points = np.array([c.points for c in cards])
    origin = points.min(axis=(0, 1))
    scale = (size - 1) / np.ptp(points, axis=(0, 1)).max()
    covered = np.zeros((size, size), np.uint8)
    out = []
    for quad in reversed(points):
        mask = np.zeros_like(covered)
        cv2.fillConvexPoly(mask, np.round((quad - origin) * scale).astype(np.int32), 1)
        out.append(float((mask & ~covered & 1).sum() / mask.sum()))
        covered |= mask
    return out[::-1]


def mark_hidden_corners(cards: Sequence[CardAnnotation]) -> list[CardAnnotation]:
    """Oznacza jako przybliżone narożniki leżące pod kartami położonymi wyżej.

    Karty podane od spodu do wierzchu. Wcześniejsze oznaczenia są zastępowane, żeby
    po usunięciu lub przesunięciu karty nie zostały nieaktualne.
    """
    quads = [c.points.astype(np.float32).reshape(-1, 1, 2) for c in cards]
    return [replace(card, approx=tuple(
        i for i, corner in enumerate(card.corners, start=1)
        if any(cv2.pointPolygonTest(quad, corner, False) > 0 for quad in quads[order:])))
        for order, card in enumerate(cards, start=1)]


def read_annotations(path: Path) -> dict[str, list[CardAnnotation]]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: (r["file"], int(r["order"])))
    out: dict[str, list[CardAnnotation]] = {}
    for r in rows:
        corners = tuple((float(r[f"x{i}"]), float(r[f"y{i}"])) for i in range(1, 5))
        out.setdefault(r["file"], []).append(
            CardAnnotation(r["card"], corners, tuple(int(v) for v in r["approx"].split())))
    return out


def write_annotations(annotations: Mapping[str, Sequence[CardAnnotation]], path: Path) -> None:
    """Zapis przez plik tymczasowy, żeby przerwanie programu nie zniszczyło wcześniejszej pracy."""
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        for file in sorted(annotations):
            for order, a in enumerate(annotations[file], start=1):
                coords = [f"{v:.1f}" for point in a.corners for v in point]
                writer.writerow([file, order, a.card, *coords, " ".join(map(str, a.approx))])
    os.replace(tmp, path)


def find_problems(annotations: Mapping[str, Sequence[CardAnnotation]],
                  expected: Mapping[str, Iterable[str]], sizes: Mapping[str, tuple[int, int]],
                  poses: Mapping[str, Sequence[CardPose]], max_error: float = 0.03) -> list[str]:
    """Niezgodności z układami i narożniki, które nie pasują do kształtu karty."""
    problems = [f"{file}: zdjęcie spoza listy" for file in sorted(set(annotations) - set(expected))]
    for file, cards in expected.items():
        done = [a.card for a in annotations.get(file, ())]
        missing = [c for c in cards if c not in done]
        extra = sorted({c for c in done if c not in set(cards) or done.count(c) > 1})
        if missing:
            problems.append(f"{file}: brak kart {' '.join(missing)}")
        if extra:
            problems.append(f"{file}: karty nadmiarowe lub powtórzone {' '.join(extra)}")
        width, height = sizes[file]
        for a, pose in zip(annotations.get(file, ()), poses.get(file, ()), strict=True):
            exact = [p for i, p in enumerate(a.corners, start=1) if i not in a.approx]
            # przecięcie krawędzi leży dalej niż zaokrąglony róg, który może być jeszcze w kadrze
            sides = a.points - np.roll(a.points, -1, axis=0)
            slack = 0.02 * float(np.linalg.norm(sides, axis=1).mean())
            if any(not (-slack <= x <= width + slack and -slack <= y <= height + slack)
                   for x, y in exact):
                problems.append(f"{file}: {a.card} ma narożnik poza kadrem")
            # zasłonięte narożniki są tylko oszacowane, więc ich błąd nie świadczy o pomyłce
            if not a.approx and pose.error > max_error:
                problems.append(f"{file}: {a.card} nie pasuje do kształtu karty "
                                f"(błąd {pose.error:.1%})")
    return problems
