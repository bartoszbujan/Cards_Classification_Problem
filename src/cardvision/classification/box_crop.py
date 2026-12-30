"""Symulowany wycinek z ramki detektora, bez korekcji perspektywy (E5, F10-T2).

Zbiór publiczny ma tylko gotowe wycinki kart. Wariant bez prostowania musi się uczyć na kartach
obróconych, pochylonych i z tłem w rogach, więc karta jest kładziona na tle, oglądana kamerą pod
losowym kątem i wycinana tą samą funkcją, której pipeline używa przy wyłączonym prostowaniu.
"""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import cv2
import numpy as np

from cardvision.geometry.rectify import RectifyConfig, crop_card
from cardvision.synth.backgrounds import BackgroundPool, list_background_files
from cardvision.synth.cards import card_mask, rounded_rect_outline
from cardvision.synth.compose import project
from cardvision.utils.experiment import REPO_ROOT

BACKGROUND_SIZE = 320
CARD_ASPECT = 88 / 63


def view_homography(size: tuple[int, int], rotation: float, tilt: float, direction: float,
                    distance: float) -> np.ndarray:
    """Obraz karty -> widok z kamery skierowanej w jej środek; skala wyniku jest dowolna.

    Kąty w stopniach. ``distance`` to odległość kamery w wysokościach karty: im mniejsza,
    tym silniejszy skrót perspektywiczny.
    """
    w, h = size
    # wycinek może mieć inną proporcję niż karta, dlatego osie są skalowane osobno
    to_plane = np.array([[1 / (CARD_ASPECT * w), 0, -0.5 / CARD_ASPECT], [0, 1 / h, -0.5], [0, 0, 1]])

    def rz(deg: float) -> np.ndarray:
        a = np.deg2rad(deg)
        return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])

    t = np.deg2rad(tilt)
    rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    r = rz(direction) @ rx @ rz(rotation - direction)
    # punkt (x, y, 0) płaszczyzny: R[:, :2] @ (x, y) + (0, 0, distance)
    camera = np.column_stack([r[:, 0], r[:, 1], [0, 0, distance]])
    return camera @ to_plane


class BoxCrop(A.ImageOnlyTransform):
    """Obraz karty RGB -> wycinek z ramki o tym samym rozmiarze, z tłem i perspektywą."""

    def __init__(self, tilt: tuple[float, float] = (0, 75), distance: tuple[float, float] = (2.5, 8),
                 box_jitter: float = 0.02, procedural_prob: float = 0.3, pattern_prob: float = 0.15,
                 backgrounds_dir: str = "data/own/backgrounds", corner_radius: float = 0.06,
                 p: float = 1.0):
        super().__init__(p=p)
        if not 0 <= tilt[0] <= tilt[1] < 85:
            raise ValueError(f"tilt poza [0, 85): {tilt}")
        if not 1 <= distance[0] <= distance[1]:
            raise ValueError(f"Nieprawidłowa odległość kamery: {distance}")
        if not 0 <= box_jitter < 0.1:
            raise ValueError(f"box_jitter poza [0, 0.1): {box_jitter}")
        self.tilt, self.distance = tuple(tilt), tuple(distance)
        self.box_jitter = box_jitter
        self.procedural_prob, self.pattern_prob = procedural_prob, pattern_prob
        self.backgrounds_dir = Path(backgrounds_dir)
        self.corner_radius = corner_radius
        self._pool: BackgroundPool | None = None

    def _backgrounds(self) -> BackgroundPool:
        # wczytywane przy pierwszym użyciu, żeby nie kopiować zdjęć do workerów
        if self._pool is None:
            files = list_background_files(REPO_ROOT / self.backgrounds_dir)
            if not files and self.procedural_prob < 1:
                raise FileNotFoundError(f"Brak zdjęć teł w {self.backgrounds_dir}")
            self._pool = BackgroundPool(files, BACKGROUND_SIZE, self.procedural_prob, self.pattern_prob)
        return self._pool

    def get_params(self) -> dict:
        # ziarno zamiast gotowych wartości: wszystkie losowania są w jednym miejscu, w apply
        return {"scene_seed": int(self.random_generator.integers(2**32))}

    def apply(self, img: np.ndarray, scene_seed: int = 0, **params) -> np.ndarray:
        rng = np.random.default_rng(scene_seed)
        h, w = img.shape[:2]
        view = view_homography((w, h), rng.uniform(0, 360), rng.uniform(*self.tilt),
                               rng.uniform(0, 360), rng.uniform(*self.distance))
        radius = self.corner_radius * w
        outline = project(view, rounded_rect_outline((w, h), radius))[0]
        lo, hi = outline.min(axis=0), outline.max(axis=0)

        # scena dwa razy większa od wycinka, żeby karta była zmniejszana, a nie powiększana
        scale = 2 * max(w, h) / (hi - lo).max()
        pad = 0.15 * (hi - lo) * scale
        to_scene = np.array([[scale, 0, pad[0] - lo[0] * scale], [0, scale, pad[1] - lo[1] * scale],
                             [0, 0, 1]])
        box_size = (hi - lo) * scale
        scene_w, scene_h = (int(v) for v in np.ceil(box_size + 2 * pad))
        matrix = to_scene @ view

        background = self._backgrounds().sample(rng)[0]
        scene = cv2.cvtColor(cv2.resize(background, (scene_w, scene_h)), cv2.COLOR_BGR2RGB)
        card = cv2.warpPerspective(img, matrix, (scene_w, scene_h), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REPLICATE)
        alpha = cv2.warpPerspective(card_mask((w, h), radius), matrix, (scene_w, scene_h),
                                    flags=cv2.INTER_LINEAR)
        scene = cv2.blendLinear(card, scene, alpha, 1 - alpha)

        jitter = rng.uniform(-self.box_jitter, self.box_jitter, 4) * np.tile(box_size, 2)
        box = np.concatenate([pad, pad + box_size]) + jitter
        return crop_card(scene, box, RectifyConfig(size=(w, h)))
