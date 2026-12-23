"""Ewaluacja całego pipeline'u: detekcja i rozpoznanie karty liczone razem (F6-T5)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from cardvision.datasets.index import read_yolo_labels
from cardvision.datasets.yolo_export import label_path_for
from cardvision.evaluation.metrics_det import match_detections
from cardvision.labels import parse_label
from cardvision.pipeline.result import CardStatus, FrameResult
from cardvision.utils.experiment import REPO_ROOT


@dataclass(frozen=True, eq=False)
class AnnotatedImage:
    path: Path
    file: str                  # ścieżka względem katalogu zbioru
    boxes: np.ndarray          # (N, 4) cx, cy, w, h znormalizowane do [0, 1]
    cards: tuple[str, ...]

    def boxes_xyxy(self, width: int, height: int) -> np.ndarray:
        center, size = self.boxes[:, :2], self.boxes[:, 2:]
        corners = np.hstack([center - size / 2, center + size / 2])
        return corners * (width, height, width, height)


def load_annotated(split_file: str | Path, split: str) -> list[AnnotatedImage]:
    """Obrazy podziału z ramkami i kodami kart z anotacji YOLO (nazwy klas z ``data.yaml``)."""
    data = json.loads(Path(split_file).read_text(encoding="utf-8"))
    if split not in data["splits"]:
        raise ValueError(f"Brak podziału {split!r} w {split_file}; dostępne: {sorted(data['splits'])}")
    root = Path(data["root"])
    root = root if root.is_absolute() else REPO_ROOT / root
    names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))["names"]
    cards = [parse_label(name) for name in names]

    out = []
    for entry in data["splits"][split]:
        label = root / label_path_for(entry["file"])
        boxes, bad = read_yolo_labels(label) if label.exists() else ((), ())
        if bad:
            raise ValueError(f"Nieczytelne wiersze anotacji w {label}: {bad}")
        coords = np.array([(b.cx, b.cy, b.w, b.h) for b in boxes], np.float64).reshape(-1, 4)
        out.append(AnnotatedImage(root / entry["file"], entry["file"], coords,
                                  tuple(cards[b.cls] for b in boxes)))
    return out


def match_cards(result: FrameResult, gt_boxes: np.ndarray, gt_cards: Iterable[str],
                iou_threshold: float = 0.5) -> Iterator[dict]:
    """Wiersz na kartę z anotacji i na fałszywą detekcję (``true`` = None).

    Dopasowanie korzysta tylko z ramek, więc pomyłka klasyfikatora nie zmienia metryk detekcji.
    """
    gt_cards = list(gt_cards)
    matched = match_detections(gt_boxes, [c.bbox for c in result.cards],
                               [c.det_confidence for c in result.cards], iou_threshold)
    found = {int(j): card for j, card in zip(matched, result.cards) if j >= 0}
    pairs = [(true, found.get(j)) for j, true in enumerate(gt_cards)]
    pairs += [(None, card) for j, card in zip(matched, result.cards) if j < 0]
    for true, card in pairs:
        yield {
            "file": result.source, "true": true,
            "pred": card.card if card else None,
            "confidence": round(card.confidence, 4) if card else None,
            "det_confidence": round(card.det_confidence, 4) if card else None,
            "rectified": card.rectified if card else None,
            "status": card.status.value if card else None,
            "score": round(card.score, 4) if card and card.score is not None else None,
        }


def _ratio(a: int, b: int) -> float | None:
    return a / b if b else None


def pipeline_summary(rows: Iterable[dict]) -> dict[str, float | int | None]:
    """Metryki z wierszy ``match_cards``; None, gdy mianownik jest zerem.

    card_accuracy:  trafność klasy wśród kart znalezionych przez detektor
    recall:         karty znalezione i poprawnie rozpoznane / wszystkie karty
    precision:      jw. / wszystkie detekcje

    Metryki ``certain_*`` dotyczą kart o statusie "pewna" (None bez progu pewności):
    coverage to ich udział wśród kart znalezionych, precision - poprawne wśród wszystkich
    pewnych, razem z fałszywymi detekcjami.
    """
    rows = list(rows)
    n_gt = sum(r["true"] is not None for r in rows)
    n_pred = sum(r["pred"] is not None for r in rows)
    matched = [r for r in rows if r["true"] is not None and r["pred"] is not None]
    correct = sum(r["true"] == r["pred"] for r in matched)
    assessed = any(r.get("status") in (CardStatus.CERTAIN, CardStatus.UNCERTAIN) for r in rows)
    certain = [r for r in rows if r.get("status") == CardStatus.CERTAIN]
    certain_matched = [r for r in certain if r["true"] is not None]
    certain_correct = sum(r["true"] == r["pred"] for r in certain_matched)
    return {
        "cards": n_gt, "detections": n_pred, "found": len(matched), "correct": correct,
        "false_detections": n_pred - len(matched),
        "detection_recall": _ratio(len(matched), n_gt),
        "card_accuracy": _ratio(correct, len(matched)),
        "recall": _ratio(correct, n_gt), "precision": _ratio(correct, n_pred),
        "rectified_share": _ratio(sum(bool(r["rectified"]) for r in matched), len(matched)),
        "certain": len(certain) if assessed else None,
        "certain_correct": certain_correct if assessed else None,
        "certain_errors": len(certain_matched) - certain_correct if assessed else None,
        "certain_false_detections": len(certain) - len(certain_matched) if assessed else None,
        "certain_coverage": _ratio(len(certain_matched), len(matched)) if assessed else None,
        "certain_precision": _ratio(certain_correct, len(certain)) if assessed else None,
    }


def median_times(results: Iterable[FrameResult]) -> dict[str, float]:
    """Mediana czasu etapów [ms]; pierwszy obraz pominięty, bo zawiera rozruch modeli."""
    results = list(results)
    results = results[1:] or results
    if not results:
        return {}
    times = {stage: float(np.median([r.times_ms[stage] for r in results]))
             for stage in results[0].times_ms}
    times["razem"] = float(np.median([r.total_ms for r in results]))
    return times
