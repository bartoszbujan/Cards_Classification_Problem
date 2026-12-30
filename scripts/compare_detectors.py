"""E7: detektor konturowy a YOLO w różnych warunkach (F10-T3).

    python scripts/compare_detectors.py tune       # siatka ustawień konturowego na S13-S15
    python scripts/compare_detectors.py evaluate   # detekcja i cały potok na zbiorach testowych
    python scripts/compare_detectors.py time       # na nieobciążonym komputerze
    python scripts/compare_detectors.py report     # tabele, wykres i ilustracja błędów

``evaluate`` korzysta z ``configs/detector/contour_tuned.yaml``, czyli z wyniku ``tune``.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from cardvision.config import build_pipeline, load_config
from cardvision.detection.contour import ContourConfig, ContourDetector, ThresholdConfig
from cardvision.detection.yolo import YoloConfig, YoloDetector
from cardvision.evaluation import plots
from cardvision.evaluation.detector_comparison import (CONDITIONS, classic_is_enough, match_rows,
                                                       summarize)
from cardvision.evaluation.metrics_det import ImageResult, mean_average_precision
from cardvision.evaluation.metrics_e2e import e2e_summary
from cardvision.evaluation.pipeline_eval import AnnotatedImage, load_annotated, match_cards
from cardvision.io.image_source import read_image
from cardvision.pipeline.card_pipeline import CardPipeline
from cardvision.utils.experiment import REPO_ROOT

CONFIGS = REPO_ROOT / "configs" / "detector"
SCENES = REPO_ROOT / "data" / "splits" / "own_scenes_v2.json"
PUBLIC = REPO_ROOT / "data" / "splits" / "detection_v1.json"
OUT = REPO_ROOT / "experiments" / "e07"
LABELS = {"yolo": "YOLO", "contour": "konturowy", "contour_tuned": "konturowy dostrojony"}


def load(split_file: Path, splits: tuple[str, ...]) -> list[AnnotatedImage]:
    return [s for split in splits for s in load_annotated(split_file, split)]


def detect_rows(detector, sample: AnnotatedImage, image: np.ndarray) -> list[dict]:
    gt = sample.boxes_xyxy(image.shape[1], image.shape[0])
    return [{"file": sample.path.name, **r} for r in match_rows(gt, sample.cards, detector.detect(image))]


def grid(base: ContourConfig) -> list[ContourConfig]:
    """Obecne ustawienia są pierwsze, więc przy remisie nic się nie zmienia."""
    thresholds = [ThresholdConfig()] + [ThresholdConfig("adaptive", "bright", block, c)
                                        for block in (51, 101, 201) for c in (5, 10, 20)]
    # filtry kształtu dodane po pierwszym strojeniu: granica 1,15 odrzucała karty pod kątem na S15
    filters = [replace(base.filters, min_aspect=a, min_quad_fit=q) for a in (1.15, 1.0) for q in (0.85, 0.7)]
    configs = [replace(base, threshold=t, morph_kernel=k, filters=f)
               for t in thresholds for k in (5, 0) for f in filters]
    return [base] + [c for c in configs if c != base]


def tune() -> None:
    base = ContourConfig.from_yaml(CONFIGS / "contour.yaml")
    samples = load(SCENES, ("tune", "tune_angle"))
    images = [read_image(s.path) for s in samples]
    configs = grid(base)

    def score(cfg: ContourConfig) -> dict:
        detector = ContourDetector(cfg)
        rows = [r for s, im in zip(samples, images) for r in detect_rows(detector, s, im)]
        t = cfg.threshold
        adaptive = t.method == "adaptive"
        result = summarize(pd.DataFrame(rows).assign(g="tune"), ["g"]).iloc[0].drop("g").to_dict()
        return {"method": t.method, "block_size": t.block_size if adaptive else None,
                "c": t.c if adaptive else None, "morph_kernel": cfg.morph_kernel,
                "min_aspect": cfg.filters.min_aspect, "min_quad_fit": cfg.filters.min_quad_fit, **result}

    with ThreadPoolExecutor(4) as pool:
        table = pd.DataFrame(pool.map(score, configs))
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    table.sort_values("f1", ascending=False, kind="stable").to_csv(OUT / "tables" / "strojenie.csv", index=False)
    best = int(table["f1"].to_numpy().argmax())
    print(table.sort_values("f1", ascending=False, kind="stable").head(12).round(3).to_string())
    print("wybrane:", configs[best])


def make_detectors(system) -> dict:
    return {"yolo": YoloDetector(system.detector_config),
            **{n: ContourDetector(ContourConfig.from_yaml(CONFIGS / f"{n}.yaml"))
               for n in ("contour", "contour_tuned")}}


def loose(detector):
    """Ten sam detektor bez progu pewności: mAP potrzebuje całej krzywej precision-recall."""
    cfg = detector.config
    if isinstance(cfg, YoloConfig):
        return YoloDetector(replace(cfg, conf=0.001, max_det=300))
    return ContourDetector(replace(cfg, filters=replace(cfg.filters, min_quad_fit=0.0)))


def evaluate() -> None:
    system = load_config("configs/pipeline/default.yaml")
    detectors = make_detectors(system)
    loose_detectors = {n: loose(d) for n, d in detectors.items()}
    base = build_pipeline(system)
    pipelines = {n: CardPipeline(d, base.classifier, system.pipeline) for n, d in detectors.items()}
    crops = pd.read_csv(REPO_ROOT / "data" / "metadata" / "crops.csv")
    covered = {(r.photo, r.card): r.visible < 1 for r in crops.itertuples()}

    rows, e2e, curves = [], [], {}
    for dataset, samples in (("own", load(SCENES, ("test", "test_angle"))),
                             ("public", load(PUBLIC, ("test",)))):
        for sample in samples:
            image = read_image(sample.path)
            gt = sample.boxes_xyxy(image.shape[1], image.shape[0])
            group = sample.path.name.split("_")[0] if dataset == "own" else "public"
            for name, detector in detectors.items():
                key = {"detector": name, "dataset": dataset, "session": group}
                rows += [{**key, **r} for r in detect_rows(detector, sample, image)]
                e2e += [{**key, **r} for r in match_cards(pipelines[name].process(image, sample.path.name),
                                                          gt, sample.cards)]
                found = ImageResult.from_detections(gt, loose_detectors[name].detect(image))
                for g in {group, dataset}:
                    curves.setdefault((name, g), []).append(found)
    table = pd.DataFrame(rows)
    table["covered"] = [covered.get((f, c), False) for f, c in zip(table["file"], table["card"])]
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "detections.csv", index=False)
    e2e = pd.DataFrame(e2e)
    e2e["covered"] = [covered.get((f, c), False) for f, c in zip(e2e["file"], e2e["true"])]
    e2e.to_csv(OUT / "pipeline_cards.csv", index=False)
    ap = [{"detector": n, "session": g, "mAP50": mean_average_precision(images, [0.5])[0.5]}
          for (n, g), images in curves.items()]
    (OUT / "map50.json").write_text(json.dumps(ap, indent=1), encoding="utf-8")


def measure_time(repeats: int) -> None:
    # Ultralytics przy imporcie wyłącza wątki OpenCV; detektor konturowy używany osobno je ma
    threads = cv2.getNumThreads()
    system = load_config("configs/pipeline/default.yaml")
    detectors = make_detectors(system)
    yolo_threads = cv2.getNumThreads()
    steps = {"contour cpu": detectors["contour"], "contour_tuned cpu": detectors["contour_tuned"],
             "yolo cpu": YoloDetector(replace(system.detector_config, device="cpu"))}
    if torch.cuda.is_available():
        steps["yolo cuda"] = detectors["yolo"]
    images = [read_image(s.path) for s in load(SCENES, ("tune", "tune_angle"))]
    times: dict[str, list[float]] = {name: [] for name in steps}
    for _ in range(repeats):
        for name, detector in steps.items():
            cv2.setNumThreads(threads if name.startswith("contour") else yolo_threads)
            for i in range(10):   # rozgrzewka przed każdą serią, jak w E5
                detector.detect(images[i])
            for image in images:
                start = time.perf_counter()
                detector.detect(image)
                times[name].append((time.perf_counter() - start) * 1000)
    result = {"images": len(images), "repeats": repeats, "cpu": platform.processor(),
              "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
              "cv2_threads": {"contour": threads, "yolo": yolo_threads},
              "measured": datetime.now().isoformat(timespec="seconds"),
              "ms_per_image": {n: {"median": float(np.median(t)), "p95": float(np.percentile(t, 95))}
                               for n, t in times.items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "time.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["ms_per_image"], indent=2))


def draw_errors(samples: dict[str, AnnotatedImage], files: list[str], detectors: dict) -> None:
    """Zielone: znalezione karty, czerwone: fałszywe detekcje, niebieskie: karty pominięte."""
    tiles = []
    for name in ("yolo", "contour_tuned"):
        for file in files:
            sample = samples[file]
            image = read_image(sample.path)
            k = 900 / max(image.shape[:2])
            gt = sample.boxes_xyxy(image.shape[1], image.shape[0])
            dets = detectors[name].detect(image)
            view = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
            found = [r["found"] for r in match_rows(gt, sample.cards, dets) if r["card"]]
            good = [any(match_rows(gt, sample.cards, [d])[i]["found"] for i in range(len(gt))) for d in dets]
            for box, color in [*((b, (20, 120, 230)) for b, f in zip(gt, found) if not f),
                               *((d.bbox, (0, 170, 60) if g else (230, 40, 40)) for d, g in zip(dets, good))]:
                p = np.round(np.asarray(box) * k).astype(int)
                cv2.rectangle(view, tuple(map(int, p[:2])), tuple(map(int, p[2:])), color, 6)
            side = np.full((900, 900, 3), 255, np.uint8)
            y, x = (900 - view.shape[0]) // 2, (900 - view.shape[1]) // 2
            side[y:y + view.shape[0], x:x + view.shape[1]] = view
            tiles.append((side, LABELS[name], CONDITIONS[file.split("_")[0]]))
    plots.image_grid(tiles, OUT / "plots" / "przyklady_bledow", len(files))


def report() -> None:
    rows = pd.read_csv(OUT / "detections.csv")
    ap = {(r["detector"], r["session"]): r["mAP50"]
          for r in json.loads((OUT / "map50.json").read_text(encoding="utf-8"))}
    total = rows[rows["dataset"] == "own"].assign(session="own")
    table = summarize(pd.concat([rows, total]), ["detector", "session"])
    table["mAP50"] = [ap[(d, s)] for d, s in zip(table["detector"], table["session"])]
    table["condition"] = table["session"].map({**CONDITIONS, "own": "razem", "public": "zbiór publiczny"})
    tables = OUT / "tables"
    tables.mkdir(parents=True, exist_ok=True)

    indexed = table.set_index(["detector", "session"])
    order = ["own", "public", *CONDITIONS]
    enough = {s: classic_is_enough(indexed.loc[("contour_tuned", s)], indexed.loc[("yolo", s)]) for s in order}
    table["classic_is_enough"] = table["session"].map(enough)
    table["order"] = table["session"].map({s: i for i, s in enumerate(order)})
    table = table.sort_values(["order", "detector"], kind="stable").drop(columns="order")
    table.to_csv(tables / "warunki.csv", index=False)

    overlap = summarize(rows[(rows["session"] == "S11") & rows["card"].notna()], ["detector", "covered"])
    overlap = overlap.drop(columns=["false", "precision", "f1"])
    overlap.to_csv(tables / "nachodzace.csv", index=False)

    cards = pd.read_csv(OUT / "pipeline_cards.csv").astype(object)
    cards = cards.where(cards.notna(), None)
    e2e = []
    for name in LABELS:
        own = cards[(cards["detector"] == name) & (cards["dataset"] == "own")]
        groups = {"own": own, "public": cards[(cards["detector"] == name) & (cards["dataset"] == "public")],
                  **{s: own[own["session"] == s] for s in CONDITIONS}}
        for group, g in groups.items():
            s = e2e_summary(g.to_dict("records"))
            low, high = s.pop("accuracy_ci95")
            e2e.append({"detector": name, "session": group, **s, "ci_low": low, "ci_high": high})
    e2e = pd.DataFrame(e2e)
    e2e.to_csv(tables / "potok.csv", index=False)

    series = [{"label": LABELS[n],
               "mean": [100 * indexed.loc[(n, s), "recall"] for s in CONDITIONS]}
              for n in ("yolo", "contour_tuned")]
    plots.bars_h(list(CONDITIONS.values()), series, "recall [%]", OUT / "plots" / "recall_warunki")

    # po jednym zdjęciu z trudnych warunków: tam, gdzie dostrojony konturowy ma najwięcej błędów
    errors = rows.assign(error=~rows["found"].astype(bool))
    errors = errors[errors["detector"] == "contour_tuned"].groupby(["session", "file"])["error"].sum()
    files = [errors[s].idxmax() for s in ("S04", "S05", "S06", "S11")]
    samples = {s.path.name: s for s in load(SCENES, ("test", "test_angle"))}
    draw_errors(samples, files, make_detectors(load_config("configs/pipeline/default.yaml")))

    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_rows", 100):
        print(table.round(3).to_string(index=False), "\n")
        print(overlap.round(3).to_string(index=False), "\n")
        print(e2e[["detector", "session", "cards", "accuracy", "ci_low", "ci_high", "wrong", "rejected",
                   "missed", "false", "false_accepted"]].round(3).to_string(index=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("tune", "evaluate", "time", "report"))
    parser.add_argument("--repeats", type=int, default=5, help="powtórzenia pomiaru czasu")
    args = parser.parse_args(argv)
    if args.part == "time":
        measure_time(args.repeats)
    else:
        {"tune": tune, "evaluate": evaluate, "report": report}[args.part]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
