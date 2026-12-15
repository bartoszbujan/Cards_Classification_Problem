"""Ocena jakości wycinka karty: ostrość (wariancja laplasjanu) i jasność (plan, sekcja 9.6).

Sama wariancja laplasjanu rośnie z kwadratem kontrastu, więc ciemny, ale ostry wycinek
wyglądał na rozmyty, a rozmyta karta z wieloma symbolami - na ostrzejszą niż ostry as
(F3-T9). Dlatego ostrość jest dzielona przez wariancję jasności wycinka: miara nie zależy
od skalowania jasności i mniej zależy od treści. Progi w konfiguracji są dobrane dla
wycinków po prostowaniu (160x224) i oznaczają tylko ostrzeżenie, nie odrzucenie karty.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

WARN_BLUR = "obraz nieostry"
WARN_DARK = "zbyt słabe oświetlenie"


@dataclass(frozen=True)
class QualityConfig:
    min_sharpness: float = 0.12
    min_brightness: float = 70.0     # średnia jasność w skali szarości, 0-255

    def __post_init__(self):
        if self.min_sharpness < 0:
            raise ValueError(f"min_sharpness musi być >= 0, jest {self.min_sharpness}")
        if not 0 <= self.min_brightness <= 255:
            raise ValueError(f"min_brightness musi być w [0, 255], jest {self.min_brightness}")


@dataclass(frozen=True)
class QualityReport:
    sharpness: float
    brightness: float
    warnings: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.warnings


def _gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image


def laplacian_variance(image: np.ndarray) -> float:
    """Wariancja laplasjanu w skali szarości - miara z planu, bez normalizacji."""
    return float(cv2.Laplacian(_gray(image).astype(np.float64), cv2.CV_64F).var())


def sharpness(image: np.ndarray) -> float:
    """Wariancja laplasjanu podzielona przez wariancję jasności; im niższa, tym bardziej rozmyty."""
    gray = _gray(image).astype(np.float64)
    contrast = gray.var()
    if contrast == 0:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_64F).var() / contrast)


def brightness(image: np.ndarray) -> float:
    """Średnia jasność w skali szarości, 0-255."""
    return float(_gray(image).mean())


def assess(image: np.ndarray, config: QualityConfig | None = None) -> QualityReport:
    cfg = config or QualityConfig()
    s, b = sharpness(image), brightness(image)
    warnings = []
    if s < cfg.min_sharpness:
        warnings.append(WARN_BLUR)
    if b < cfg.min_brightness:
        warnings.append(WARN_DARK)
    return QualityReport(s, b, tuple(warnings))
