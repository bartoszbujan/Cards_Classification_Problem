"""Ustawienie karty względem aparatu na podstawie czterech narożników."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CardPose:
    camera_tilt: float   # stopnie: płaszczyzna karty względem płaszczyzny matrycy
    view_angle: float    # stopnie: prosta aparat-karta względem prostopadłej do karty
    error: float         # błąd odwzorowania narożników jako ułamek średniego boku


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


def orient_by_shape(corners: np.ndarray, image_size: tuple[int, int], focal: float,
                    card_size: tuple[float, float]) -> np.ndarray:
    """Poprawia wybór krótszego boku karty w wyniku ``order_corners`` (F7-T13).

    Przy dużym kącie dłuższy bok karty wygląda na zdjęciu na krótszy i karta byłaby prostowana
    z obrotem o 90 stopni. Zostaje ustawienie lepiej pasujące do wymiarów karty.
    """
    c = np.asarray(corners, np.float64).reshape(4, 2)
    # drugie ustawienie z tą samą konwencją: pierwszy jest bok położony wyżej
    turned = min((np.roll(c, -1, axis=0), np.roll(c, 1, axis=0)), key=lambda q: q[0, 1] + q[1, 1])
    try:
        errors = [card_pose(q, image_size, focal, card_size).error for q in (c, turned)]
    except cv2.error:
        return c
    return turned if errors[1] < errors[0] else c
