"""Kontrolowane pogarszanie zdjęć i wyznaczanie granicy działania systemu (E10, F10-T7)."""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

GAMMA = 2.2
# szum matrycy w skali liniowej 0-1: część zależna od liczby fotonów i stały szum odczytu
SHOT_NOISE, READ_NOISE = 5e-4, 1e-5


def darken(image: np.ndarray, exposure: float, seed: int = 0) -> np.ndarray:
    """Zdjęcie naświetlone ``exposure`` razy słabiej, z szumem, bez rozjaśniania przez telefon."""
    light = (image.astype(np.float32) / 255) ** GAMMA * exposure
    noise = np.random.default_rng(seed).standard_normal(image.shape, np.float32)
    light += noise * np.sqrt(SHOT_NOISE * light + READ_NOISE)
    return (np.clip(light, 0, 1) ** (1 / GAMMA) * 255).round().astype(np.uint8)


def color_cast(image: np.ndarray, ratio: float, warm: bool) -> np.ndarray:
    """Barwa światła: ``ratio`` razy mniej niebieskiego niż czerwonego (ciepła) albo odwrotnie (zimna)."""
    gain = np.array([1 / ratio, ratio ** -0.5, 1.0])   # BGR
    gain = gain if warm else gain[::-1]
    return (image * gain ** (1 / GAMMA)).round().astype(np.uint8)


def tilt_homography(size: tuple[int, int], focal: float, tilt_deg: float, direction_deg: float,
                    corners: np.ndarray, margin: float = 0.02) -> np.ndarray:
    """Homografia zdjęcia z góry na widok tego samego stołu przy pochyleniu ``tilt_deg``.

    Stół obraca się wokół punktu na osi optycznej, a aparat odsuwa się tylko tyle, żeby
    wszystkie narożniki ``(N, 2)`` zostały w kadrze - tak samo postąpiłby fotografujący.
    """
    w, h = size
    k = np.array([[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]], np.float64)
    a = np.deg2rad(direction_deg)
    rotation = cv2.Rodrigues(np.deg2rad(tilt_deg) * np.array([np.cos(a), np.sin(a), 0.0]))[0]
    pts = np.hstack([np.asarray(corners, np.float64).reshape(-1, 2), np.ones((np.size(corners) // 2, 1))])
    low, high = margin * np.array([w, h]), (1 - margin) * np.array([w, h])
    for distance in np.geomspace(1, 5, 200):
        plane = np.column_stack([rotation[:, 0], rotation[:, 1], [0, 0, distance]])
        matrix = k @ plane @ np.linalg.inv(k)
        p = pts @ matrix.T
        if (p[:, 2] <= 0).any():
            continue
        xy = p[:, :2] / p[:, 2:]
        if (xy >= low).all() and (xy <= high).all():
            return matrix
    raise ValueError(f"Karty nie mieszczą się w kadrze przy pochyleniu {tilt_deg}")


def warp_points(matrix: np.ndarray, corners: np.ndarray) -> np.ndarray:
    return cv2.perspectiveTransform(np.asarray(corners, np.float64).reshape(-1, 1, 2), matrix).reshape(-1, 4, 2)


def warp_photo(image: np.ndarray, matrix: np.ndarray, tilt_deg: float, direction_deg: float) -> np.ndarray:
    """Zdjęcie po homografii; odsłonięty brzeg dostaje kolor krawędzi stołu."""
    # rozmycie wzdłuż ściskanego kierunku zapobiega aliasingowi
    sigma = 0.35 * max(0.0, 1 / np.cos(np.deg2rad(tilt_deg)) - 1)
    if sigma > 0.1:
        along_y = abs(np.cos(np.deg2rad(direction_deg))) > 0.5
        image = cv2.GaussianBlur(image, (0, 0), sigmaX=0.01 if along_y else sigma, sigmaY=sigma if along_y else 0.01)
    edge = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    border = [float(v) for v in np.median(edge, axis=0)]
    return cv2.warpPerspective(image, matrix, image.shape[1::-1], flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def first_level(levels: Sequence, values: Sequence[float], limit: float, below: bool = True):
    """Pierwszy poziom, przy którym wartość spada poniżej ``limit`` (lub go przekracza); None - nie osiągnięto."""
    for level, value in zip(levels, values, strict=True):
        if (value < limit) if below else (value > limit):
            return level
    return None
