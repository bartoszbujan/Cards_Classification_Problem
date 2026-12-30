"""System jednoetapowy (YOLO z 52 klasami) w postaci porównywalnej z całym potokiem (E6, F10-T5)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from cardvision.detection import postprocess as pp
from cardvision.detection.base import Detection
from cardvision.detection.yolo import YoloConfig, YoloDetector
from cardvision.labels import index_to_card
from cardvision.pipeline.result import CardResult, CardStatus, FrameResult
from cardvision.utils.timing import StageTimer


def to_cards(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, size: tuple[int, int],
             config: YoloConfig, threshold: float | None = None) -> tuple[CardResult, ...]:
    """Ramki z klasami -> karty; z dwóch nazw tej samej karty zostaje pewniejsza.

    Filtr pola i NMS jak w detektorze dwuetapowym, NMS bez podziału na klasy.
    """
    w, h = size
    cards: dict[int, str] = {}
    detections = []
    for (x0, y0, x1, y1), score, cls in zip(boxes, scores, classes, strict=True):
        x0, x1 = np.clip((x0, x1), 0, w)
        y0, y1 = np.clip((y0, y1), 0, h)
        if x1 > x0 and y1 > y0:
            detection = Detection((x0, y0, x1, y1), float(score))
            cards[id(detection)] = index_to_card(int(cls))
            detections.append(detection)
    f = config.filters
    kept = pp.nms(pp.filter_area(detections, float(w * h), f.min_area, f.max_area), f.nms_iou)

    def status(score: float) -> CardStatus:
        if threshold is None:
            return CardStatus.NOT_ASSESSED
        return CardStatus.CERTAIN if score >= threshold else CardStatus.UNCERTAIN

    return tuple(CardResult(d.bbox, d.det_confidence, ((cards[id(d)], d.det_confidence),), rectified=False,
                            status=status(d.det_confidence), score=d.det_confidence) for d in kept)


class SingleStageRecognizer:
    """Ten sam ``process`` co w ``CardPipeline``, ale karta pochodzi wprost z detektora."""

    def __init__(self, config: YoloConfig, threshold: float | None = None):
        self.config = config
        self.threshold = threshold
        self.model = YoloDetector(config).model

    def process(self, image: np.ndarray, source: str | None = None) -> FrameResult:
        cfg = self.config
        h, w = image.shape[:2]
        timer = StageTimer()
        with timer.stage("detekcja"):
            b = self.model.predict(image, imgsz=cfg.imgsz, conf=cfg.conf, max_det=cfg.max_det,
                                   device=cfg.device, verbose=False)[0].boxes
            cards = to_cards(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy(), (w, h),
                             cfg, self.threshold)
        return FrameResult((w, h), cards, timer.times_ms, source=source)


def single_stage_config(base: YoloConfig, weights: str) -> YoloConfig:
    """Ustawienia detektora z potoku, zmienione są tylko wagi."""
    return replace(base, weights=weights)


def paired_comparison(first: Iterable[bool], second: Iterable[bool]) -> dict:
    """Dokładny test McNemara na tych samych kartach."""
    a, b = np.asarray(list(first), bool), np.asarray(list(second), bool)
    if a.shape != b.shape:
        raise ValueError(f"Różna liczba kart: {len(a)} i {len(b)}")
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    return {"cards": len(a), "both": int((a & b).sum()), "only_first": only_a, "only_second": only_b,
            "neither": int((~a & ~b).sum()), "p_value": float(binomtest(only_a, n).pvalue) if n else 1.0}


def choose_system(accuracy: dict[str, float], p_value: float, cpu_ms: dict[str, float],
                  alpha: float = 0.05) -> str:
    """Reguła E6: istotnie wyższa dokładność end-to-end, a bez istotnej różnicy krótszy czas na CPU."""
    if p_value < alpha:
        return max(accuracy, key=accuracy.get)
    return min(cpu_ms, key=cpu_ms.get)


def without_threshold(rows: pd.DataFrame) -> pd.DataFrame:
    """Te same rozpoznania, gdy system przyjmuje każdą znalezioną kartę."""
    return rows.assign(status=rows["status"].where(rows["status"].isna(), CardStatus.NOT_ASSESSED.value))


def data_explain_gap(accuracy: dict[str, float], p_value: float, max_gap: float = 0.10) -> bool:
    """Reguła E6b na kartach zasłoniętych (``current``, ``retrained``, ``one_stage``).

    O wyniku E6 zadecydowały dane, jeśli douczony system jest istotnie lepszy od obecnego
    i najwyżej o ``max_gap`` gorszy od jednoetapowego.
    """
    better = accuracy["retrained"] > accuracy["current"] and p_value < 0.05
    return better and accuracy["one_stage"] - accuracy["retrained"] <= max_gap + 1e-9
