"""Narożniki karty: wyznaczanie z konturu i porządkowanie z kartą w pionie."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

METHODS = ("polygon", "min_area_rect")


@dataclass(frozen=True)
class CornerConfig:
    approx_eps: float = 0.02      # tolerancja approxPolyDP jako ułamek obwodu
    fallback_max_vertices: int = 6

    def __post_init__(self):
        if not 0 < self.approx_eps < 1:
            raise ValueError(f"approx_eps musi być w (0, 1), jest {self.approx_eps}")
        if self.fallback_max_vertices < 4:
            raise ValueError(f"fallback_max_vertices musi być >= 4, jest {self.fallback_max_vertices}")


@dataclass(frozen=True, eq=False)
class Quad:
    corners: np.ndarray   # (4, 2): lewy górny, prawy górny, prawy dolny, lewy dolny
    method: str           # polygon - wierzchołki konturu; min_area_rect - przybliżenie


def _polygon_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def order_corners(points) -> np.ndarray:
    """Porządkuje 4 punkty: lewy górny, prawy górny, prawy dolny, lewy dolny karty w pionie.

    Najpierw kolejność zgodna z ruchem wskazówek zegara wokół środka, potem wybór
    punktu startowego tak, żeby pierwszy bok (górna krawędź po prostowaniu) był
    krótszym bokiem karty. Z dwóch krótszych boków wybierany jest wyżej położony
    (przy remisie - bardziej na lewo). Sama suma i różnica współrzędnych zawodzi przy
    karcie obróconej o ~45 stopni, stąd sortowanie kątowe.
    Karta leżąca poziomo zostaje więc obrócona o 90 stopni; pozostaje niejednoznaczność
    obrotu o 180 stopni. Indeksy narożne są względem niej symetryczne, ale cała karta
    nie (asy, nieparzysta liczba oczek) - dlatego klasyfikator uczy się na obu
    orientacjach (augmentacja obrotem o 180 stopni, plan, sekcja 6.2).
    """
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if pts.shape != (4, 2):
        raise ValueError(f"Oczekiwano 4 punktów, jest {pts.shape[0]}")
    center = pts.mean(axis=0)
    # oś y obrazu rośnie w dół, więc rosnący kąt to ruch zgodny ze wskazówkami zegara
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    pts = pts[np.argsort(angles)]

    # pole dopiero po sortowaniu - w kolejności wejściowej "na krzyż" wyszłoby ~0
    scale = max(np.ptp(pts, axis=0).max(), 1e-12)
    if _polygon_area(pts) < 1e-6 * scale**2 or len(np.unique(pts.round(9), axis=0)) < 4:
        raise ValueError("Punkty zdegenerowane (współliniowe lub powtórzone)")

    side = np.linalg.norm(pts - np.roll(pts, -1, axis=0), axis=1)   # bok i -> i+1
    # sumy przeciwległych boków - odporne na skrócenie perspektywiczne jednego z nich
    start_candidates = (0, 2) if side[0] + side[2] <= side[1] + side[3] else (1, 3)

    def top_key(i: int):
        mid = (pts[i] + pts[(i + 1) % 4]) / 2
        return (round(mid[1], 6), round(mid[0], 6))

    start = min(start_candidates, key=top_key)
    return np.roll(pts, -start, axis=0)


def card_angle(corners: np.ndarray) -> float:
    """Kąt (stopnie, -90..90] dłuższej osi karty względem pionu, dla uporządkowanych narożników.

    Dodatni - karta obrócona zgodnie ze wskazówkami zegara, tak jak widać ją na obrazie.
    """
    c = np.asarray(corners, dtype=np.float64)
    # od środka górnej do środka dolnej krawędzi
    axis = (c[2] + c[3]) / 2 - (c[0] + c[1]) / 2
    return float(np.degrees(np.arctan2(-axis[0], axis[1])))


def find_corners(contour, config: CornerConfig | None = None) -> Quad | None:
    """Cztery uporządkowane narożniki z konturu albo None, gdy nie da się ich wyznaczyć.

    Kontur jest najpierw zastępowany otoczką wypukłą - wcięcia od zasłonięć
    i odblasków przy krawędzi nie zwiększają wtedy liczby wierzchołków.
    Przy 5..fallback_max_vertices wierzchołkach (np. zaokrąglony róg nie został
    uproszczony) zwracany jest obrócony prostokąt minAreaRect - przybliżenie,
    które traci perspektywę, oznaczone jako ``min_area_rect``.
    """
    cfg = config or CornerConfig()
    cnt = np.asarray(contour, dtype=np.float32).reshape(-1, 1, 2)
    if len(cnt) < 4:
        return None
    hull = cv2.convexHull(cnt)
    eps = cfg.approx_eps * cv2.arcLength(hull, closed=True)
    approx = cv2.approxPolyDP(hull, eps, closed=True).reshape(-1, 2)

    try:
        if len(approx) == 4 and cv2.isContourConvex(approx.reshape(-1, 1, 2)):
            return Quad(order_corners(approx), "polygon")
        if 4 <= len(approx) <= cfg.fallback_max_vertices:
            box = cv2.boxPoints(cv2.minAreaRect(hull))
            return Quad(order_corners(box), "min_area_rect")
    except ValueError:
        return None
    return None
