"""Pomiar czasu etapów przetwarzania obrazu (wymaganie C7)."""

from __future__ import annotations

import time
from contextlib import contextmanager


class StageTimer:
    """Zbiera czasy nazwanych etapów w milisekundach, w kolejności pierwszego wystąpienia.

    Etap zmierzony kilka razy (np. prostowanie kolejnych kart) jest sumowany. Etapów nie
    należy zagnieżdżać, bo ``total_ms`` policzyłby ten sam czas dwukrotnie. Obliczenia na
    GPU są asynchroniczne: etap musi kończyć się pobraniem wyniku na CPU, inaczej zmierzone
    zostanie tylko zlecenie pracy.
    """

    def __init__(self):
        self._times: dict[str, float] = {}

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - start) * 1000
            self._times[name] = self._times.get(name, 0.0) + elapsed

    @property
    def times_ms(self) -> dict[str, float]:
        return dict(self._times)

    @property
    def total_ms(self) -> float:
        return sum(self._times.values())
