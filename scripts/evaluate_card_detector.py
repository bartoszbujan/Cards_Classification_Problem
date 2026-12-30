"""Kontrola detektora jednoetapowego z 52 klasami (F10-T4): walidacja i zdjęcia ``tune``.

    python scripts/evaluate_card_detector.py --run experiments/2026-12-30_e06_yolo-n-cards_s42

mAP liczone jest osobno dla zdjęć i scen, bo na zdjęciach ``val`` jest tylko 21 z 52 kart.
Zbiory testowe nie są tu używane; porównanie z systemem dwuetapowym to F10-T5.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import pandas as pd
import yaml

from cardvision.detection.postprocess import iou
from cardvision.evaluation.metrics_det import match_detections
from cardvision.evaluation.pipeline_eval import load_annotated
from cardvision.io.image_source import read_image
from cardvision.labels import CARDS
from cardvision.utils.experiment import REPO_ROOT

SCENES = REPO_ROOT / "data" / "splits" / "own_scenes_v2.json"


def validate(model, images: Path, single_class: bool) -> dict:
    """``single_class``: to samo położenie, ale bez oceny, która to karta."""
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data.yaml"
        data.write_text(yaml.safe_dump({"train": images.as_posix(), "val": images.as_posix(),
                                        "nc": 52, "names": list(CARDS)}, allow_unicode=True), encoding="utf-8")
        r = model.val(data=str(data), imgsz=640, batch=16, workers=1, plots=False, verbose=False,
                      single_cls=single_class, project=tmp, name="val")
    return {"mAP50": float(r.box.map50), "mAP50-95": float(r.box.map),
            "precision": float(r.box.mp), "recall": float(r.box.mr)}


def tune_rows(model, split: str, conf: float) -> list[dict]:
    rows = []
    for s in load_annotated(SCENES, split):
        image = read_image(s.path)
        b = model.predict(image, imgsz=640, conf=conf, verbose=False)[0].boxes
        boxes, scores = b.xyxy.cpu().numpy(), b.conf.cpu().numpy()
        pred = [CARDS[int(c)] for c in b.cls]
        gt = s.boxes_xyxy(image.shape[1], image.shape[0])
        matched = match_detections(gt, list(boxes), list(scores), 0.5)
        found = {int(j): i for i, j in enumerate(matched) if j >= 0}
        for j, card in enumerate(s.cards):
            i = found.get(j)
            rows.append({"split": split, "file": s.path.name, "true": card,
                         "pred": None if i is None else pred[i],
                         "confidence": None if i is None else round(float(scores[i]), 4)})
        # największe IoU z kartą odróżnia drugą etykietę tej samej karty od detekcji na tle
        rows += [{"split": split, "file": s.path.name, "true": None, "pred": pred[i],
                  "confidence": round(float(scores[i]), 4),
                  "overlap": round(max(iou(boxes[i], g) for g in gt), 3)}
                 for i, j in enumerate(matched) if j < 0]
    return rows


def main(argv: list[str] | None = None) -> int:
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args(argv)
    run = args.run if args.run.is_absolute() else REPO_ROOT / args.run
    weights = str(run / "weights" / "best.pt")
    data = REPO_ROOT / "data" / "processed" / "detection_cards"

    result = {"conf_tune": args.conf, "val": {}, "tune": {}}
    for name, images in (("photos", data / "real" / "images" / "val"), ("scenes", data / "v5_val" / "images")):
        result["val"][name] = {kind: validate(YOLO(weights), images, single)
                               for kind, single in (("cards", False), ("location_only", True))}
    model = YOLO(weights)
    table = pd.DataFrame([r for s in ("tune", "tune_angle") for r in tune_rows(model, s, args.conf)])
    for split, g in table.groupby("split", sort=False):
        real = g[g["true"].notna()]
        result["tune"][split] = {"cards": len(real), "found": int(real["pred"].notna().sum()),
                                 "correct": int((real["pred"] == real["true"]).sum()),
                                 "extra": int(g["true"].isna().sum()),
                                 "extra_on_card": int((g["overlap"] >= 0.5).sum())}
    table.to_csv(run / "metrics" / "tune_cards.csv", index=False)
    (run / "metrics" / "val_split.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
