"""Powtórzenie pomiarów z faz 5-8, po których w rejestrze zostały same liczby.

Stan sprzed zmian odtwarzany jest dawnymi wagami i ustawieniami w obecnym kodzie. Wyniki
trafiają do ``experiments/f5-f8_repeat/<część>.json``.

    python scripts/repeat_measurements.py
    python scripts/repeat_measurements.py corners_own focal --limit 5 --out data/interim/proba
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from cardvision.config import build_pipeline, load_config
from cardvision.datasets.annotations import bounding_box, read_annotations, visible_fractions
from cardvision.datasets.own_crops import make_crops
from cardvision.datasets.own_index import load_own_photos
from cardvision.detection import postprocess as pp
from cardvision.detection.contour import ContourConfig, ContourDetector
from cardvision.evaluation.corner_eval import (WHOLE, align, convergence_slope, corner_rows,
                                               corner_summary)
from cardvision.evaluation.metrics_det import ImageResult, detection_summary, match_detections
from cardvision.evaluation.pipeline_eval import load_annotated, match_cards, pipeline_summary
from cardvision.geometry.rectify import crop_card, warp_card
from cardvision.io.image_source import read_image
from cardvision.labels import card_to_index
from cardvision.pipeline.checks import WARN_EDGE, WARN_OVERLAP, overlap_fractions
from cardvision.utils.experiment import REPO_ROOT

SPLITS = REPO_ROOT / "data" / "splits"
SYNTHETIC = REPO_ROOT / "data" / "synthetic"
METADATA = REPO_ROOT / "data" / "metadata"
BASE = load_config(REPO_ROOT / "configs" / "pipeline" / "default.yaml")

BOXES_V2 = "models/detector/2026-12-18_f5-t5_yolo-n_s42.pt"
DETECTORS = {   # wagi kolejnych wersji detektora
    "f5-t8": "models/detector/2026-12-19_f5-t8_yolo-n-v3_s42_release.pt",
    "f7-t12a": "models/detector/2026-12-22_f7-t12a_yolo-n-pose-v3_s42_release.pt",
    "f7-t12b": "models/detector/2026-12-22_f7-t12b_yolo-n-pose-v4_s42_2_release.pt",
    "f7-t13": "models/detector/2026-12-23_f7-t13_yolo-n-pose-tilt_s42_release.pt",
}
TURNS = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def variant(weights: str, focal: float | None = None, **pipeline):
    """Potok z podanym detektorem; ``focal=None`` to wybór orientacji sprzed F7-T13."""
    cfg = replace(BASE, detector_config=replace(BASE.detector_config, weights=weights))
    rectify = replace(cfg.pipeline.rectify, orient_focal=focal)
    return build_pipeline(replace(cfg, pipeline=replace(cfg.pipeline, rectify=rectify, **pipeline)))


def own_corners(split: str) -> dict[str, tuple[np.ndarray, list[float]]]:
    """Nazwa zdjęcia -> narożniki (N, 4, 2) i widoczna część kart."""
    scenes = json.loads((SPLITS / "own_scenes_v2.json").read_text(encoding="utf-8"))
    annotations = read_annotations(METADATA / "annotations.csv")
    names = [Path(e["file"]).name for e in scenes["splits"][split]]
    return {n: (np.array([c.points for c in annotations[n]]), visible_fractions(annotations[n]))
            for n in names}


def scenes(name: str, limit: int | None) -> list[tuple[Path, np.ndarray, list[float]]]:
    folder = SYNTHETIC / name
    lines = (folder / "scenes.jsonl").read_text(encoding="utf-8").splitlines()[:limit]
    return [(folder / "images" / s["image"], np.array([c["corners"] for c in s["cards"]]).reshape(-1, 4, 2),
             [c["visible"] for c in s["cards"]]) for s in map(json.loads, lines)]


def counts(rows: list[dict]) -> dict:
    s = pipeline_summary(rows)
    return {k: s[k] for k in ("cards", "found", "correct", "false_detections", "rectified_share")}


def run_own(pipeline, split: str, limit: int | None) -> dict:
    """Karty rozpoznane i błąd narożników na własnych zdjęciach, w jednym przejściu."""
    truth = own_corners(split)
    rows, corners, turned, turned_wrong = [], [], 0, 0
    sessions: dict[str, list[dict]] = {}
    by_kind: dict[str, list[dict]] = {"whole": [], "covered": []}
    for sample in load_annotated(SPLITS / "own_scenes_v2.json", split)[:limit]:
        image = read_image(sample.path)
        h, w = image.shape[:2]
        result = pipeline.process(image, sample.file)
        true, visible = truth[Path(sample.file).name]
        # etykiety YOLO powstały z tych samych anotacji, w tej samej kolejności
        matched = list(match_cards(result, sample.boxes_xyxy(w, h), sample.cards))
        rows += matched
        for row, part in zip(matched, visible):
            by_kind["covered" if part < WHOLE else "whole"].append(row)
        part, _ = corner_rows(result.cards, true, visible)
        corners += part
        sessions.setdefault(Path(sample.file).name.split("_")[0], []).extend(part)
        for j, r in enumerate(part):
            card = None if r["card"] is None else result.cards[r["card"]]
            if card is not None and card.corners is not None and align(card.corners, true[j])[1] % 2:
                turned += 1
                turned_wrong += matched[j]["true"] != matched[j]["pred"]
    return {"all": counts(rows), **{k: counts(v) for k, v in by_kind.items() if v},
            "corners": corner_summary(corners),
            "corners_by_session": {s: corner_summary(v)["whole"] for s, v in sessions.items()},
            "rectified_turned_90": turned, "rectified_turned_90_wrong": turned_wrong}


def run_public(pipeline, limit: int | None, iou: float = 0.5) -> dict:
    rows = []
    for sample in load_annotated(SPLITS / "detection_v1.json", "val")[:limit]:
        image = read_image(sample.path)
        h, w = image.shape[:2]
        rows += match_cards(pipeline.process(image, sample.file), sample.boxes_xyxy(w, h), sample.cards, iou)
    out = counts(rows)
    for name, flag in (("rectified", True), ("not_rectified", False)):
        part = [r for r in rows if r["true"] and r["pred"] and r["rectified"] is flag]
        out[name] = {"found": len(part), "correct": sum(r["true"] == r["pred"] for r in part)}
    return out


def run_scenes(pipeline, name: str, limit: int | None) -> dict:
    rows, false = [], 0
    for path, true, visible in scenes(name, limit):
        part, wrong = corner_rows(pipeline.process(read_image(path)).cards, true, visible)
        rows += part
        false += wrong
    return {**corner_summary(rows), "false_detections": false}


def variants_f7_t12(limit):
    """F7-T12: detektor sprzed zmiany oraz warianty a i b."""
    out = {}
    for name in ("f5-t8", "f7-t12a", "f7-t12b"):
        pipe = variant(DETECTORS[name])
        out[name] = {"tune": run_own(pipe, "tune", limit), "val": run_public(pipe, limit),
                     "v4_val": run_scenes(pipe, "v4_val", limit)}
        if name != "f7-t12a":   # wariant a nie był mierzony na test
            out[name]["test"] = run_own(pipe, "test", limit)
    return out


def variants_f7_t13(limit):
    """F7-T13: detektory i wybór orientacji karty; klucz to detektor i ogniskowa."""
    plan = {("f7-t12b", None): ("tune_angle", "test_angle"),
            ("f7-t13", None): ("tune", "tune_angle", "test_angle", "val"),
            ("f7-t13", 0.75): ("tune", "tune_angle", "val"),
            ("f7-t13", 1.0): ("tune", "tune_angle", "test_angle", "val", "test"),
            ("f7-t13", 1.5): ("tune", "tune_angle", "val")}
    out = {}
    for (name, focal), sets in plan.items():
        pipe = variant(DETECTORS[name], focal)
        out[f"{name}, orient_focal={focal}"] = {
            s: run_public(pipe, limit) if s == "val" else run_own(pipe, s, limit) for s in sets}
    return out


def direction(limit):
    """F7-T13: te same zdjęcia obrócone; błąd narożników i nachylenie zbieżności."""
    own = {s: [(REPO_ROOT / "data/own/images" / n, *v) for n, v in own_corners(s).items()][:limit]
           for s in ("tune", "tune_angle")}
    data = {**own, "focal_f15_t37": scenes("focal_f15_t37", min(80, limit or 80))}
    out = {}
    for name in ("f7-t12b", "f7-t13"):
        pipe = variant(DETECTORS[name])
        out[name] = {}
        for source, items in data.items():
            for turn, code in TURNS.items():
                if turn in (90, 270) and source != "tune_angle":
                    continue
                rows, pairs = [], []
                for path, true, visible in items:
                    image = read_image(path)
                    h, w = image.shape[:2]
                    x, y = true[..., 0], true[..., 1]
                    points = {0: true, 90: np.stack([h - y, x], -1), 180: np.stack([w - x, h - y], -1),
                              270: np.stack([y, w - x], -1)}[turn]
                    cards = pipe.process(image if code is None else cv2.rotate(image, code)).cards
                    part, _ = corner_rows(cards, points, visible)
                    rows += part
                    pairs += [(cards[r["card"]].corners, points[j]) for j, r in enumerate(part)
                              if not r["covered"] and r["card"] is not None
                              and cards[r["card"]].corners is not None]
                out[name][f"{source}, {turn}"] = {**corner_summary(rows)["whole"],
                                                  "convergence_slope": convergence_slope(pairs)}
    return out


def focal(limit):
    """F7-T13: wpływ ogniskowej i pochylenia na narożniki, detektor z F7-T12."""
    pipe = variant(DETECTORS["f7-t12b"])
    return {name: run_scenes(pipe, name, limit)
            for name in (f"focal_{f}_t{t}" for t in (0, 22, 37, 45) for f in ("f15", "f075"))}


def missing_reason(image: np.ndarray, detection, segment) -> str:
    """Dlaczego w ramce nie ma wiarygodnego konturu: pierwszy niespełniony warunek największego."""
    h, w = image.shape[:2]
    mx, my = detection.width * segment.margin, detection.height * segment.margin
    x0, y0, x1, y1 = detection.bbox
    x0, y0 = max(0, int(np.floor(x0 - mx))), max(0, int(np.floor(y0 - my)))
    crop = image[y0:min(h, int(np.ceil(y1 + my))), x0:min(w, int(np.ceil(x1 + mx)))]
    contours, _ = cv2.findContours(ContourDetector(segment.contour).binarize(crop), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return "brak konturu"
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    f = segment.contour.filters
    area = pp.contour_area(contour) / (crop.shape[0] * crop.shape[1])
    if area > f.max_area:
        return "obejmuje cały wycinek"
    if area < f.min_area:
        return "za mały"
    shape = pp.quad_shape(contour, f.approx_eps)
    if shape is None or shape.fit < f.min_quad_fit:
        return "niepodobny do czworokąta"
    if not f.min_aspect <= shape.aspect <= f.max_aspect:
        return "proporcje poza zakresem"
    return "niezgodny z ramką"


def rectification(limit):
    """F6-T5: prostowanie z konturu w ramce YOLO na publicznym val."""
    segment = BASE.pipeline.segment
    filters = replace(segment.contour.filters, min_aspect=1.0)
    square = replace(segment, contour=replace(segment.contour, filters=filters))
    weights = DETECTORS["f5-t8"]
    standard = variant(weights)
    contour = variant(weights)
    contour.detector = ContourDetector(ContourConfig.from_yaml(REPO_ROOT / "configs/detector/contour.yaml"))
    reasons: Counter[str] = Counter()
    for sample in load_annotated(SPLITS / "detection_v1.json", "val")[:limit]:
        image = read_image(sample.path)
        for d in standard.detector.detect(image):
            if not standard._rectify(image, d).rectified:
                reasons[missing_reason(image, d, segment)] += 1
    return {"yolo + prostowanie": run_public(standard, limit),
            "yolo bez prostowania": run_public(variant(weights, rectify_enabled=False), limit),
            "kontury + prostowanie": run_public(contour, limit),
            "yolo + prostowanie, min_aspect 1,0": run_public(variant(weights, segment=square), limit),
            "yolo + prostowanie, min_iou 0,7": run_public(
                variant(weights, segment=replace(segment, min_iou=0.7)), limit),
            "przyczyny braku prostowania": dict(reasons.most_common())}


def warnings(limit):
    """F8-T7: ostrzeżenia na własnym test i odległości, z których dobrano progi."""
    pipe = build_pipeline(BASE)

    def kinds(split):
        truth = own_corners(split)
        for sample in load_annotated(SPLITS / "own_scenes_v2.json", split)[:limit]:
            cards = pipe.process(read_image(sample.path)).cards
            name = Path(sample.file).name
            true, visible = truth[name]
            boxes = np.hstack([true.min(axis=1), true.max(axis=1)])
            match = match_detections(boxes, [c.bbox for c in cards], [c.det_confidence for c in cards])
            fan = min(visible) < WHOLE
            overlaps = overlap_fractions([c.corners for c in cards])
            for card, j, overlap in zip(cards, match, overlaps):
                kind = ("fałszywe detekcje" if j < 0 else "zasłonięte" if visible[j] < WHOLE
                        else "całe, na wierzchu" if fan else "całe, osobno")
                yield kind, card, overlap

    table: dict[str, Counter] = {}
    for kind, card, _ in kinds("test"):
        table.setdefault(kind, Counter()).update({
            "found": 1, "overlap_warning": WARN_OVERLAP in card.warnings,
            "edge_warning": WARN_EDGE in card.warnings, "uncertain": card.status.value != "pewna"})
    overlaps: dict[str, list[float]] = {}
    for kind, _, overlap in kinds("tune"):
        overlaps.setdefault(kind, []).append(overlap)

    edges = []
    for sample in load_annotated(SPLITS / "detection_v1.json", "val")[:limit]:
        image = read_image(sample.path)
        h, w = image.shape[:2]
        for card in pipe.process(image).cards:
            x0, y0, x1, y1 = card.bbox
            edges.append(min(x0 / w, y0 / h, 1 - x1 / w, 1 - y1 / h))
    return {"own_test": {k: dict(v) for k, v in table.items()},
            "tune_overlap": {k: {"cards": len(v), "min": min(v), "max": max(v)}
                             for k, v in overlaps.items()},
            "val_edge_distance_lowest": [round(e, 5) for e in sorted(edges)[:20]]}


def ultralytics_metrics(limit):
    """F5-T7: własne metryki i metryki Ultralytics z tych samych predykcji (próg 0,001)."""
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator

    images: list[ImageResult] = []

    class Recorder(DetectionValidator):
        """Zapamiętuje ramki dokładnie takie, z jakich Ultralytics liczy metryki."""

        def update_metrics(self, preds, batch):
            super().update_metrics(preds, batch)
            for truth, pred in zip(self._prepare_batch(batch), preds):
                images.append(ImageResult(*(v.cpu().numpy().astype(np.float64) for v in (
                    truth["bboxes"], pred["bboxes"], pred["conf"]))))

    out = {}
    for split in ("val", "test"):
        for size, rect in ((672, True), (640, False)):
            images.clear()
            metrics = YOLO(str(REPO_ROOT / BOXES_V2)).val(
                validator=Recorder, data=str(REPO_ROOT / "data/processed/detection/dataset.yaml"),
                split=split, imgsz=640, rect=rect, conf=0.001, plots=False, verbose=False, workers=0,
                project=str(REPO_ROOT / "data/interim/ultralytics_val"), name="v", exist_ok=True)
            own = detection_summary(images)
            out[f"{split}, {size} px"] = {
                "images": len(images),
                "mAP50": {"own": own["mAP50"], "ultralytics": float(metrics.box.map50)},
                "mAP50-95": {"own": own["mAP50-95"], "ultralytics": float(metrics.box.map)}}
    return out


def manual_corners(limit):
    """F7-T12, F7-T13: klasyfikator na ręcznych narożnikach i na wycinku z idealnej ramki."""
    classifier = build_pipeline(BASE).classifier
    cfg = BASE.pipeline.rectify
    annotations = read_annotations(METADATA / "annotations.csv")
    out = {}
    for split in ("tune", "tune_angle"):
        table: dict[str, Counter] = {}
        for name in list(own_corners(split))[:limit]:
            image = read_image(REPO_ROOT / "data" / "own" / "images" / name)
            h, w = image.shape[:2]
            cards = annotations[name]
            crops = {"manual_corners": [warp_card(image, c.points, cfg.size)[0] for c in cards],
                     "perfect_box": [crop_card(image, bounding_box(c, w, h), cfg) for c in cards]}
            pred = {k: classifier.predict(v).argmax(1) for k, v in crops.items()}
            for i, (c, part) in enumerate(zip(cards, visible_fractions(cards))):
                table.setdefault("covered" if part < WHOLE else "whole", Counter()).update(
                    {"cards": 1, **{k: bool(v[i] == card_to_index(c.card)) for k, v in pred.items()}})
        out[split] = {k: dict(v) for k, v in table.items()}
    return out


def perfect_score(limit):
    """F7-T10: czy 100% na własnych całych kartach nie wynika z błędu w ewaluacji."""
    test = {Path(e["file"]).name for e in
            json.loads((SPLITS / "own_scenes_v1.json").read_text(encoding="utf-8"))["splits"]["test"]}
    annotations = read_annotations(METADATA / "annotations.csv")
    crops, labels = [], []
    for photo in [p for p in load_own_photos(METADATA) if Path(p.file).name in test][:limit]:
        image = read_image(REPO_ROOT / "data" / "own" / "images" / photo.file)
        for row, crop in make_crops(photo, image, annotations[photo.file]):
            if float(row["visible"]) == 1:
                crops.append(crop)
                labels.append(card_to_index(row["card"]))
    order = np.random.default_rng(42).permutation(len(crops))
    crops, labels = [crops[i] for i in order], np.array(labels)[order]
    classifier = build_pipeline(BASE).classifier
    size = crops[0].shape[1], crops[0].shape[0]
    inputs = {"bez zmian, losowa kolejność": crops,
              "obrót o 90°": [cv2.resize(cv2.rotate(c, cv2.ROTATE_90_CLOCKWISE), size) for c in crops],
              "szary obraz": [np.full_like(c, 128) for c in crops]}
    return {"cards": len(crops), "correct": {
        name: int((np.concatenate([classifier.predict(images[i:i + 64]) for i in range(0, len(images), 64)])
                   .argmax(1) == labels).sum()) for name, images in inputs.items()}}


PARTS = {f.__name__: f for f in (variants_f7_t12, variants_f7_t13, direction, focal, rectification,
                                 warnings, ultralytics_metrics, manual_corners, perfect_score)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("parts", nargs="*", help=f"części pomiaru: {', '.join(PARTS)}; domyślnie wszystkie")
    parser.add_argument("--limit", type=int, help="najwyżej tyle zdjęć na zbiór (próba)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "experiments" / "f5-f8_repeat")
    args = parser.parse_args(argv)
    if unknown := set(args.parts) - set(PARTS):
        parser.error(f"nieznane części: {sorted(unknown)}")
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.parts or PARTS:
        start = time.perf_counter()
        results = PARTS[name](args.limit)
        info = {"description": PARTS[name].__doc__, "classifier": BASE.classifier_weights,
                "detectors": {"f5-t5": BOXES_V2, **DETECTORS}, "limit": args.limit}
        (args.out / f"{name}.json").write_text(
            json.dumps({**info, "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"{name}: {time.perf_counter() - start:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
