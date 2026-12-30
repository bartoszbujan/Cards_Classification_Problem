"""E6: system jednoetapowy (YOLO z 52 klasami) a dwuetapowy potok (F10-T5).

    python scripts/compare_architectures.py threshold  # próg jednoetapowego na S13-S15
    python scripts/compare_architectures.py evaluate   # jeden przebieg na zbiorach testowych
    python scripts/compare_architectures.py time       # na nieobciążonym komputerze
    python scripts/compare_architectures.py report     # tabele, wykres i ilustracja błędów
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml

from cardvision.classification.selective import choose_threshold, threshold_stats
from cardvision.config import build_pipeline, load_config
from cardvision.evaluation import plots
from cardvision.evaluation.detector_comparison import CONDITIONS
from cardvision.evaluation.metrics_e2e import card_outcome, e2e_summary
from cardvision.evaluation.pipeline_eval import AnnotatedImage, load_annotated, match_cards
from cardvision.evaluation.single_stage import (SingleStageRecognizer, choose_system, paired_comparison,
                                                single_stage_config, without_threshold)
from cardvision.io.image_source import read_image
from cardvision.utils.experiment import REPO_ROOT

SCENES = REPO_ROOT / "data" / "splits" / "own_scenes_v2.json"
PUBLIC = REPO_ROOT / "data" / "splits" / "detection_v1.json"
OUT = REPO_ROOT / "experiments" / "e06"
RUNS = {"one_stage": ["2026-12-30_e06_yolo-n-cards_s42"],
        "two_stage": ["2026-12-23_f7-t13_yolo-n-pose-tilt_s42", "2026-12-17_f4-t9_resnet18_s42"]}
WEIGHTS = f"models/detector/{RUNS['one_stage'][0]}.pt"
LABELS = {"two_stage": "dwuetapowy", "one_stage": "jednoetapowy"}


def one_stage(system, threshold: float | None, device: str | None = None) -> SingleStageRecognizer:
    cfg = single_stage_config(system.detector_config, WEIGHTS)
    return SingleStageRecognizer(replace(cfg, device=device), threshold)


def system_rows(systems: dict, dataset: str, samples: list[AnnotatedImage]) -> list[dict]:
    rows = []
    for sample in samples:
        image = read_image(sample.path)
        gt = sample.boxes_xyxy(image.shape[1], image.shape[0])
        session = sample.path.name.split("_")[0] if dataset != "public" else "public"
        for name, system in systems.items():
            rows += [{"system": name, "dataset": dataset, "session": session, **r}
                     for r in match_cards(system.process(image, sample.path.name), gt, sample.cards)]
    return rows


def records(rows: pd.DataFrame) -> list[dict]:
    rows = rows.astype(object)
    return rows.where(rows.notna(), None).to_dict("records")


def read_threshold() -> float:
    return json.loads((OUT / "threshold.json").read_text(encoding="utf-8"))["chosen"]["threshold"]


def select_threshold(rows: pd.DataFrame, lowest: float, target: float) -> dict:
    """Reguła z F8-T4 na kartach znalezionych; siatka od progu detektora, niżej nie ma detekcji."""
    found = rows[rows["true"].notna() & rows["pred"].notna()]
    correct = (found["pred"] == found["true"]).to_numpy()
    grid = np.arange(round(lowest * 100), 100) / 100
    table = [threshold_stats(found["score"].to_numpy(float), correct, t) for t in grid]
    return {"cards": int(rows["true"].notna().sum()), "found": len(found), "correct": int(correct.sum()),
            "false": int(rows["true"].isna().sum()), "chosen": choose_threshold(table, target)}


def threshold() -> None:
    system = load_config("configs/pipeline/default.yaml")
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "experiments" / "threshold.yaml").read_text(encoding="utf-8"))
    samples = [s for split in ("tune", "tune_angle") for s in load_annotated(SCENES, split)]
    model = {"one_stage": one_stage(system, None)}
    # val zostaje dla porównania: jedyne dwie niezgodności to tam błędy anotacji, więc progu nie wyznacza
    result = {name: select_threshold(pd.DataFrame(system_rows(model, name, s)), system.detector_config.conf,
                                     cfg["target_accuracy"])
              for name, s in (("tune", samples), ("public", load_annotated(PUBLIC, "val")))}
    chosen = result["tune"]["chosen"]
    if chosen is None:
        raise SystemExit("Żaden próg nie spełnia celu na tune")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "threshold.json").write_text(json.dumps(
        {"split": "tune + tune_angle", "target_accuracy": cfg["target_accuracy"], **result["tune"],
         "public_val": result["public"]}, indent=2), encoding="utf-8")
    print("próg:", chosen)

    systems = {"two_stage": build_pipeline(system), "one_stage": one_stage(system, chosen["threshold"])}
    tune = pd.DataFrame(system_rows(systems, "tune", samples))
    tune.to_csv(OUT / "tune_cards.csv", index=False)
    for name, g in tune.groupby("system", sort=False):
        print("tune", name, e2e_summary(records(g)))


def evaluate() -> None:
    path = OUT / "cards.csv"
    if path.exists():
        raise SystemExit(f"{path} już istnieje; zbiory testowe są mierzone raz")
    system = load_config("configs/pipeline/default.yaml")
    systems = {"two_stage": build_pipeline(system), "one_stage": one_stage(system, read_threshold())}
    own = [s for split in ("test", "test_angle") for s in load_annotated(SCENES, split)]
    rows = pd.DataFrame(system_rows(systems, "own", own)
                        + system_rows(systems, "public", load_annotated(PUBLIC, "test")))
    crops = pd.read_csv(REPO_ROOT / "data" / "metadata" / "crops.csv")
    covered = {(r.photo, r.card): r.visible < 1 for r in crops.itertuples()}
    rows["covered"] = [covered.get((f, c), False) for f, c in zip(rows["file"], rows["true"])]
    rows.to_csv(path, index=False)


def measure_time(repeats: int) -> None:
    config = load_config("configs/pipeline/default.yaml")
    limit = read_threshold()
    systems = {}
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        on_device = replace(config, device=device, detector_config=replace(config.detector_config, device=device))
        systems[("two_stage", device)] = build_pipeline(on_device)
        systems[("one_stage", device)] = one_stage(config, limit, device)
    samples = [s for split in ("tune", "tune_angle") for s in load_annotated(SCENES, split)]
    images = [read_image(s.path) for s in samples]
    rows = []
    for _ in range(repeats):
        for (name, device), system in systems.items():
            for image in images[:10]:   # rozgrzewka przed każdą serią, jak w E5
                system.process(image)
            for sample, image in zip(samples, images):
                start = time.perf_counter()
                system.process(image)
                rows.append({"system": name, "device": device, "cards": len(sample.cards),
                             "ms": (time.perf_counter() - start) * 1000})
    t = pd.DataFrame(rows)
    # na zdjęciach tune jest 2-5 albo 8-9 kart
    t["group"] = np.where(t["cards"] <= 5, "2-5", "8-9")
    result = [{"system": s, "device": d, "cards": g, "median": float(x["ms"].median()),
               "p95": float(x["ms"].quantile(0.95))}
              for part in (t.assign(group="all"), t) for (s, d, g), x in part.groupby(["system", "device", "group"])]
    (OUT / "time.json").write_text(json.dumps(
        {"images": len(images), "repeats": repeats, "cpu": platform.processor(),
         "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
         "torch_threads": torch.get_num_threads(), "cv2_threads": cv2.getNumThreads(),
         "measured": datetime.now().isoformat(timespec="seconds"), "ms_per_image": result},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(pd.DataFrame(result).round(1).to_string(index=False))


def train_seconds(runs: list[str]) -> float:
    return sum(json.loads((REPO_ROOT / "experiments" / r / "metrics" / "summary.json")
                          .read_text(encoding="utf-8"))["train_time_s"] for r in runs)


def draw_errors(rows: pd.DataFrame, files: list[str]) -> None:
    """Zielone: karty poprawne, czerwone: błędne, żółte: odrzucone, niebieskie: pominięte."""
    colors = {"correct": (0, 170, 60), "wrong": (230, 40, 40), "rejected": (240, 170, 0), "missed": (20, 120, 230)}
    samples = {s.path.name: s for split in ("test", "test_angle") for s in load_annotated(SCENES, split)}
    tiles = []
    for name in LABELS:
        for file in files:
            sample, image = samples[file], read_image(samples[file].path)
            k = 900 / max(image.shape[:2])
            view = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
            cards = [r for r in records(rows[(rows["system"] == name) & (rows["file"] == file)]) if r["true"]]
            for box, card in zip(sample.boxes_xyxy(image.shape[1], image.shape[0]) * k, cards, strict=True):
                color = colors[card_outcome(card)]
                x0, y0, x1, y1 = np.round(box).astype(int).tolist()
                cv2.rectangle(view, (x0, y0), (x1, y1), color, 6)
                text = card["pred"] or "-"
                (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
                cv2.rectangle(view, (x0, y0), (x0 + tw + 12, y0 + th + 16), color, -1)
                cv2.putText(view, text, (x0 + 6, y0 + th + 8), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 3)
            side = np.full((900, 900, 3), 255, np.uint8)
            y, x = (900 - view.shape[0]) // 2, (900 - view.shape[1]) // 2
            side[y:y + view.shape[0], x:x + view.shape[1]] = view
            tiles.append((side, LABELS[name], CONDITIONS[file.split("_")[0]]))
    plots.image_grid(tiles, OUT / "plots" / "przyklady_bledow", len(files))


def same_threshold_source(rows: pd.DataFrame) -> dict:
    """Kontrola po wynikach: próg dwuetapowego też dobrany na tune, jak w jednoetapowym.

    Próg produkcyjny (0,91) pochodzi z publicznego val, więc różnica w tabeli głównej łączy
    wpływ architektury i pochodzenia progu.
    """
    target = json.loads((OUT / "threshold.json").read_text(encoding="utf-8"))["target_accuracy"]
    tune = pd.read_csv(OUT / "tune_cards.csv")
    own = rows[rows["dataset"] == "own"]
    out, correct = {}, {}
    for name in LABELS:
        chosen = select_threshold(tune[tune["system"] == name], 0.0 if name == "two_stage" else 0.25, target)["chosen"]
        g = own[own["system"] == name]
        certain = g["score"] >= chosen["threshold"]
        g = g.assign(status=np.where(certain, "pewna", "niepewna"))
        g.loc[g["pred"].isna(), "status"] = None
        cards = records(g)
        out[name] = {"threshold": chosen["threshold"], **e2e_summary(cards)}
        correct[name] = [card_outcome(r) == "correct" for r in cards if r["true"]]
    return {**out, "paired": paired_comparison(correct["two_stage"], correct["one_stage"])}


def report() -> None:
    rows = pd.read_csv(OUT / "cards.csv")
    tables = OUT / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    own = rows["dataset"] == "own"
    groups = {"own": own, "own_whole": own & ~rows["covered"], "own_covered": own & rows["covered"],
              "public": rows["dataset"] == "public", **{s: rows["session"] == s for s in CONDITIONS}}
    names = {"own": "własne razem", "own_whole": "własne, całe", "own_covered": "własne, zasłonięte",
             "public": "zbiór publiczny", **CONDITIONS}

    summary, pairs = [], []
    for mode, data in (("threshold", rows), ("all", without_threshold(rows))):
        for group, mask in groups.items():
            part = data[mask]
            correct = {}
            for name in LABELS:
                cards = records(part[part["system"] == name])
                s = e2e_summary(cards)
                low, high = s.pop("accuracy_ci95")
                if group in ("own_whole", "own_covered"):   # fałszywa detekcja nie jest ani cała, ani zasłonięta
                    s.update(false=None, false_accepted=None, false_share=None)
                summary.append({"mode": mode, "group": group, "name": names[group], "system": name, **s,
                                "ci_low": low, "ci_high": high})
                # wiersze kart są w kolejności anotacji, więc oba systemy da się zestawić parami
                correct[name] = [(r["file"], r["true"], card_outcome(r) == "correct") for r in cards if r["true"]]
            if [c[:2] for c in correct["two_stage"]] != [c[:2] for c in correct["one_stage"]]:
                raise ValueError(f"Inna kolejność kart w grupie {group}")
            pairs.append({"mode": mode, "group": group, **paired_comparison(
                (c[2] for c in correct["two_stage"]), (c[2] for c in correct["one_stage"]))})
    summary, pairs = pd.DataFrame(summary), pd.DataFrame(pairs)
    pairs = pairs.rename(columns={"only_first": "only_two_stage", "only_second": "only_one_stage"})
    summary.to_csv(tables / "wyniki.csv", index=False)
    pairs.to_csv(tables / "pary.csv", index=False)

    ms = {(r["system"], r["device"], r["cards"]): r["median"]
          for r in json.loads((OUT / "time.json").read_text(encoding="utf-8"))["ms_per_image"]}
    main_rows = summary[(summary["mode"] == "threshold") & (summary["group"] == "own")].set_index("system")
    accuracy = main_rows["accuracy"].to_dict()
    p = float(pairs[(pairs["mode"] == "threshold") & (pairs["group"] == "own")]["p_value"].iloc[0])
    cpu = {n: ms[(n, "cpu", "all")] for n in LABELS}
    decision = {"accuracy": accuracy, "p_value": p, "cpu_ms": cpu,
                "train_min": {n: train_seconds(RUNS[n]) / 60 for n in LABELS},
                "chosen": choose_system(accuracy, p, cpu)}
    (OUT / "decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

    control = same_threshold_source(rows)
    (OUT / "same_threshold_source.json").write_text(json.dumps(control, indent=2), encoding="utf-8")

    plots.scatter([{"label": LABELS[n], "x": cpu[n], "y": 100 * accuracy[n], "x_std": 0, "y_std": 0} for n in LABELS],
                  "czas przetwarzania zdjęcia na CPU [ms]", "dokładność end-to-end [%]", OUT / "plots" / "dokladnosc_czas")
    shown = summary[(summary["mode"] == "threshold") & summary["group"].isin(CONDITIONS)]
    plots.bars_h(list(CONDITIONS.values()),
                 [{"label": LABELS[n], "mean": (100 * shown[shown["system"] == n]["accuracy"]).tolist()} for n in LABELS],
                 "dokładność end-to-end [%]", OUT / "plots" / "warunki")

    # po jednym zdjęciu z czterech sesji, w których model jednoetapowy ma najwięcej kart niepoprawnych
    bad = rows[own & rows["true"].notna() & (rows["system"] == "one_stage")]
    bad = bad.assign(error=[card_outcome(r) != "correct" for r in records(bad)])
    sessions = bad.groupby("session")["error"].sum().sort_values(ascending=False, kind="stable").index[:4]
    per_file = bad.groupby(["session", "file"])["error"].sum()
    draw_errors(rows, [per_file[s].idxmax() for s in sessions])

    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.max_rows", 100):
        print(summary[["mode", "name", "system", "cards", "accuracy", "ci_low", "ci_high", "wrong", "rejected",
                       "missed", "false", "false_accepted"]].round(3).to_string(index=False), "\n")
        print(pairs.round(4).to_string(index=False), "\n")
    print(json.dumps(decision, indent=2))
    print("progi z tego samego zbioru:", json.dumps(control))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("threshold", "evaluate", "time", "report"))
    parser.add_argument("--repeats", type=int, default=5, help="powtórzenia pomiaru czasu")
    args = parser.parse_args(argv)
    if args.part == "time":
        measure_time(args.repeats)
    else:
        {"threshold": threshold, "evaluate": evaluate, "report": report}[args.part]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
