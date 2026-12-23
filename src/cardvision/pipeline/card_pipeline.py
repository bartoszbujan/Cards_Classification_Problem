"""Pełna ścieżka: obraz -> detekcja -> prostowanie -> klasyfikacja -> FrameResult."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from cardvision.classification.base import CardClassifier
from cardvision.classification.selective import MEASURES, confidence_score
from cardvision.detection.base import CardDetector, Detection
from cardvision.geometry.corners import CornerConfig
from cardvision.geometry.rectify import RectifiedCard, RectifyConfig, rectify
from cardvision.geometry.segment import SegmentConfig, add_contour
from cardvision.labels import index_to_card
from cardvision.pipeline.checks import (WARN_NO_CARDS, WARN_UNCERTAIN, CheckConfig,
                                        layout_warnings)
from cardvision.pipeline.result import CardResult, CardStatus, FrameResult
from cardvision.preprocessing.quality import QualityConfig, assess
from cardvision.utils.timing import StageTimer


@dataclass(frozen=True)
class DecisionConfig:
    """Próg pewności wyznaczony na walidacji (F8-T4)."""

    threshold: float
    measure: str = "max"

    def __post_init__(self):
        if isinstance(self.threshold, bool) or not 0 <= self.threshold <= 1:
            raise ValueError(f"threshold musi być w [0, 1], jest {self.threshold}")
        if self.measure not in MEASURES:
            raise ValueError(f"nieznana miara {self.measure!r}; dostępne: {MEASURES}")

    def assess(self, probs: np.ndarray) -> tuple[CardStatus, float]:
        """Status karty i wartość miary dla wektora prawdopodobieństw."""
        score = min(float(confidence_score(probs[None], self.measure)[0]), 1.0)
        return CardStatus.CERTAIN if score >= self.threshold else CardStatus.UNCERTAIN, score


@dataclass(frozen=True)
class PipelineConfig:
    rectify_enabled: bool = True     # False - same cropy z ramek (porównanie w E5)
    top_k: int = 3
    segment: SegmentConfig = field(default_factory=SegmentConfig)
    corners: CornerConfig = field(default_factory=CornerConfig)
    rectify: RectifyConfig = field(default_factory=RectifyConfig)
    quality: QualityConfig = field(default_factory=QualityConfig)
    checks: CheckConfig = field(default_factory=CheckConfig)
    decision: DecisionConfig | None = None   # bez progu karty zostają nieocenione

    def __post_init__(self):
        if self.top_k < 1:
            raise ValueError(f"top_k musi być >= 1, jest {self.top_k}")
        if self.decision is not None and self.top_k < 2:
            raise ValueError("top_k musi być >= 2, bo dla niepewnej karty podawane są dwie hipotezy")


class CardPipeline:
    """Spina dowolny detektor i klasyfikator; skalowanie wejścia należy do każdego z nich."""

    def __init__(self, detector: CardDetector, classifier: CardClassifier,
                 config: PipelineConfig | None = None):
        self.detector = detector
        self.classifier = classifier
        self.config = config or PipelineConfig()

    def _rectify(self, image: np.ndarray, detection: Detection) -> RectifiedCard:
        cfg = self.config
        if not cfg.rectify_enabled:
            detection = replace(detection, corners=None, contour=None)
        elif detection.corners is None and detection.contour is None:
            detection = add_contour(image, detection, cfg.segment)
        return rectify(image, detection, cfg.rectify, cfg.corners)

    def _top_k(self, probs: np.ndarray) -> tuple[tuple[str, float], ...]:
        order = np.argsort(-probs, kind="stable")[:self.config.top_k]
        # suma softmaxu we float32 potrafi minimalnie przekroczyć 1
        return tuple((index_to_card(int(i)), min(float(probs[i]), 1.0)) for i in order)

    def process(self, image: np.ndarray, source: str | None = None) -> FrameResult:
        """Rozpoznaje karty na obrazie BGR uint8; kolejność kart jak w wyniku detektora."""
        h, w = image.shape[:2]
        timer = StageTimer()
        with timer.stage("detekcja"):
            detections = self.detector.detect(image)
        with timer.stage("prostowanie"):
            crops = [self._rectify(image, d) for d in detections]
        with timer.stage("jakość"):
            quality = [assess(c.image, self.config.quality) for c in crops]
            layout = layout_warnings([d.bbox for d in detections], [c.corners for c in crops],
                                     (w, h), self.config.checks)
        with timer.stage("klasyfikacja"):
            probs = self.classifier.predict([c.image for c in crops])

        decision = self.config.decision
        assessed = [decision.assess(p) if decision else (CardStatus.NOT_ASSESSED, None)
                    for p in probs]
        cards = [
            CardResult(bbox=d.bbox, det_confidence=d.det_confidence, top_k=self._top_k(p),
                       rectified=c.rectified, corners=c.corners, status=status,
                       score=score, warnings=(
                           *((WARN_UNCERTAIN,) if status is CardStatus.UNCERTAIN else ()),
                           *position, *q.warnings))
            for d, c, q, position, p, (status, score)
            in zip(detections, crops, quality, layout, probs, assessed)
        ]
        return FrameResult((w, h), cards, timer.times_ms, source=source,
                           warnings=() if cards else (WARN_NO_CARDS,))
