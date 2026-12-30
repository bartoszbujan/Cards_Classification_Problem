"""Porównanie detektorów kart w podziale na warunki zdjęć (E7, F10-T3)."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from cardvision.detection.base import Detection
from cardvision.evaluation.metrics_det import match_detections
from cardvision.evaluation.own_report import wilson_interval

# warunki ustalone przed pomiarem; opis sesji w data/metadata/sessions.csv
CONDITIONS = {
    "S01": "odniesienie", "S12": "inna talia", "S10": "różna liczba kart",
    "S02": "flesz", "S04": "słabe światło", "S05": "jasne tło", "S06": "wzorzyste tło",
    "S07": "kąt 15–30°", "S08": "kąt 30–45°", "S09": "kąt >45°", "S16": "kąt 15–60°",
    "S11": "karty nachodzące",
}
MAX_LOSS = 0.05   # największa strata recall i precision, przy której klasyczne CV wystarcza


def match_rows(gt: np.ndarray, cards: Iterable[str], detections: list[Detection],
               iou_threshold: float = 0.5) -> list[dict]:
    """Wiersz na kartę z anotacji i na fałszywą detekcję (``card`` = None)."""
    matched = match_detections(gt, [d.bbox for d in detections],
                               [d.det_confidence for d in detections], iou_threshold)
    found = set(matched[matched >= 0].tolist())
    rows = [{"card": card, "found": j in found} for j, card in enumerate(cards)]
    return rows + [{"card": None, "found": False} for j in matched if j < 0]


def summarize(rows: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Recall, precision i F1 z wierszy ``match_rows`` w grupach ``by``."""
    out = []
    for key, g in rows.groupby(by, sort=False):
        real = g["card"].notna()
        n, tp, fp = int(real.sum()), int(g["found"].sum()), int((~real).sum())
        low, high = wilson_interval(tp, n) if n else (None, None)
        out.append({**dict(zip(by, key, strict=True)), "cards": n, "found": tp, "false": fp,
                    "recall": tp / n if n else None, "recall_low": low, "recall_high": high,
                    "precision": tp / (tp + fp) if tp + fp else None,
                    "f1": 2 * tp / (n + tp + fp) if n + tp + fp else None})
    return pd.DataFrame(out)


def classic_is_enough(classic: pd.Series, learned: pd.Series, max_loss: float = MAX_LOSS) -> bool:
    """Reguła E7: recall i precision niższe od detektora uczonego najwyżej o ``max_loss``."""
    if classic["found"] == 0:
        return False
    # zapas na błąd zaokrągleń przy różnicy równej dokładnie progowi
    return all(learned[m] - classic[m] <= max_loss + 1e-9 for m in ("recall", "precision"))
