"""E10: odporność na światło, kąt i zasłonięcia (F10-T7).

Część na prawdziwych zdjęciach korzysta z rozpoznań zapisanych w E6b. Granice działania
wyznaczane są na zdjęciach S01 pogarszanych obliczeniowo i na nowych scenach z generatora.

    python scripts/generate_synthetic.py --config configs/data/synthetic_e10.yaml --count 800 --name e10
    python scripts/evaluate_robustness.py check    # symulacja kąta wobec S07-S09
    python scripts/evaluate_robustness.py stress   # jeden pomiar wszystkich poziomów
    python scripts/evaluate_robustness.py enhance  # CLAHE i balans bieli na oryginałach
    python scripts/evaluate_robustness.py time     # na nieobciążonym komputerze
    python scripts/evaluate_robustness.py report
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import cv2
import numpy as np
import pandas as pd
import torch
from compare_architectures import one_stage, records
from report_calibration import COLUMNS, read_selection

from cardvision.config import build_pipeline, load_config
from cardvision.datasets.annotations import read_annotations
from cardvision.datasets.own_index import load_own_photos
from cardvision.evaluation import plots
from cardvision.evaluation.metrics_e2e import e2e_summary
from cardvision.evaluation.pipeline_eval import load_annotated, match_cards
from cardvision.evaluation.robustness import (color_cast, darken, first_level, tilt_homography, warp_photo,
                                              warp_points)
from cardvision.io.image_source import read_image
from cardvision.pipeline.card_pipeline import DecisionConfig
from cardvision.preprocessing.enhance import ENHANCEMENTS
from cardvision.utils.experiment import REPO_ROOT

DATA = REPO_ROOT / "data"
OUT = REPO_ROOT / "experiments" / "e10"
SCENES = DATA / "splits" / "own_scenes_v3.json"
SYNTHETIC = DATA / "synthetic" / "e10"
LABELS = {"current": "dwuetapowy", "retrained": "dwuetapowy, douczony", "one_stage": "jednoetapowy"}
ONE_STAGE_THRESHOLD = 0.69   # E6

# poziomy i granice ustalone przed pomiarem
EXPOSURES = (4, 8, 16, 32, 64)         # ile razy mniej światła
CASTS = (1.5, 2.0, 3.0, 5.0, 8.0)      # stosunek czerwonego do niebieskiego albo odwrotnie
TILTS = (50, 60, 70, 75, 80)
CHECK = {25: "S07", 35: "S08", 45: "S09"}
MAX_CHECK_GAP = 0.05
DIRECTIONS = (0, 90)                   # stół pochylony wokół osi poziomej i pionowej zdjęcia
VISIBLE = np.arange(1.0, 0.1, -0.1).round(1)   # górne końce przedziałów widocznej części
MIN_CORRECT, MAX_WRONG = 0.90, 0.01
SERIES = {"dark": "mniej światła [razy]", "warm": "dominanta ciepła", "cold": "dominanta zimna",
          "tilt": "pochylenie [°]", "visible": "widoczna część karty [%]"}


def systems(device: str | None = None) -> dict:
    config, selection = load_config("configs/pipeline/default.yaml"), read_selection()
    if device:
        config = replace(config, device=device, detector_config=replace(config.detector_config, device=device))
    s = selection["retrained"]
    retrained = replace(
        config, classifier_weights=f"experiments/{s['run']}/weights/best.pt", temperature=s["temperature"],
        pipeline=replace(config.pipeline, decision=DecisionConfig(measure=s["selected_measure"],
                                                                  threshold=s["threshold"])))
    return {"current": build_pipeline(config), "retrained": build_pipeline(retrained),
            "one_stage": one_stage(config, ONE_STAGE_THRESHOLD, device)}


def boxes(corners: np.ndarray) -> np.ndarray:
    return np.hstack([corners.min(axis=1), corners.max(axis=1)])


def run(models: dict, image: np.ndarray, gt: np.ndarray, cards, file: str, **info) -> list[dict]:
    return [{**info, "system": name, **row} for name, model in models.items()
            for row in match_cards(model.process(image, file), gt, cards)]


def own_photos(session: str):
    annotations = read_annotations(DATA / "metadata" / "annotations.csv")
    for photo in load_own_photos(DATA / "metadata"):
        if photo.session_id == session:
            cards = annotations[photo.file]
            yield (photo, read_image(DATA / "own" / "images" / photo.file),
                   np.array([c.corners for c in cards]), [c.card for c in cards])


def halve(image: np.ndarray) -> np.ndarray:
    return cv2.resize(image, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


def tilted(photo, image, corners, tilt: float, direction: float) -> tuple[np.ndarray, np.ndarray]:
    matrix = tilt_homography(photo.size, photo.focal, tilt, direction, corners)
    return halve(warp_photo(image, matrix, tilt, direction)), warp_points(matrix, corners) / 2


def once(path) -> None:
    if path.exists():
        raise SystemExit(f"{path} już istnieje; pomiar jest jednorazowy")
    path.parent.mkdir(parents=True, exist_ok=True)


def share_correct(rows: pd.DataFrame) -> float:
    return e2e_summary(records(rows))["accuracy"]


def with_final_status(cards: pd.DataFrame) -> pd.DataFrame:
    """Rozpoznania z E6b ze statusem według progów z E9 i E6."""
    selection = read_selection()
    accepted = pd.Series(False, index=cards.index)
    for name in LABELS:
        mask = cards["system"] == name
        if name == "one_stage":
            accepted |= mask & (cards["score"] >= ONE_STAGE_THRESHOLD)
        else:
            s = selection[name]
            accepted |= mask & (cards[COLUMNS[s["selected_measure"]]] >= s["threshold"])
    status = np.where(accepted, "pewna", "niepewna").astype(object)
    status[cards["pred"].isna()] = None
    return cards.assign(status=status)


def real_cards() -> pd.DataFrame:
    cards = pd.read_csv(REPO_ROOT / "experiments" / "e06b" / "cards.csv")
    cards = with_final_status(cards[cards["dataset"] != "public"].reset_index(drop=True))
    crops = pd.read_csv(DATA / "metadata" / "crops.csv")
    angle = {(r.photo, r.card): r.view_angle for r in crops.itertuples()}
    cards["view_angle"] = [angle.get((f, c), np.nan) for f, c in zip(cards["file"], cards["true"])]
    cards["n_cards"] = cards["file"].map(crops.groupby("photo")["card"].count())
    return cards


def check() -> None:
    """Symulowane pochylenie musi dawać wynik zbliżony do prawdziwych sesji pod kątem."""
    once(OUT / "check.csv")
    models, rows = systems(), []
    for photo, image, corners, cards in own_photos("S01"):
        for tilt in CHECK:
            for direction in DIRECTIONS:
                view, moved = tilted(photo, image, corners, tilt, direction)
                rows += run(models, view, boxes(moved), cards, photo.file, level=tilt, direction=direction)
    rows = pd.DataFrame(rows)
    rows.to_csv(OUT / "check.csv", index=False)
    real, table = real_cards(), []
    for tilt, session in CHECK.items():
        for name in LABELS:
            sim = rows[(rows["level"] == tilt) & (rows["system"] == name)]
            true = real[(real["session"] == session) & (real["system"] == name)]
            table.append({"tilt": tilt, "session": session, "system": name, "simulated": share_correct(sim),
                          "real": share_correct(true), "score_simulated": sim["score"].median(),
                          "score_real": true["score"].median()})
    table = pd.DataFrame(table)
    table["agrees"] = (table["simulated"] - table["real"]).abs() <= MAX_CHECK_GAP
    (OUT / "tables").mkdir(exist_ok=True)
    table.to_csv(OUT / "tables" / "symulacja_kata.csv", index=False)
    print(table.round(4).to_string(index=False))


def stress() -> None:
    once(OUT / "stress.csv")
    models, rows = systems(), []
    for index, (photo, image, corners, cards) in enumerate(own_photos("S01")):
        half, gt = halve(image), boxes(corners / 2)
        versions = [("original", 0, half)] + [("dark", e, darken(half, 1 / e, index)) for e in EXPOSURES]
        versions += [(kind, c, color_cast(half, c, kind == "warm")) for kind in ("warm", "cold") for c in CASTS]
        for series, level, view in versions:
            for enhance in (None, *ENHANCEMENTS):
                ready = ENHANCEMENTS[enhance](view) if enhance else view
                rows += run(models, ready, gt, cards, photo.file, series=series, level=level,
                            enhance=enhance or "none")
        for tilt in TILTS:
            for direction in DIRECTIONS:
                view, moved = tilted(photo, image, corners, tilt, direction)
                rows += run(models, view, boxes(moved), cards, photo.file, series="tilt", level=tilt,
                            enhance="none", direction=direction)
    for line in (SYNTHETIC / "scenes.jsonl").read_text(encoding="utf-8").splitlines():
        scene = json.loads(line)
        image = read_image(SYNTHETIC / "images" / scene["image"])
        found = run(models, image, np.array([c["bbox"] for c in scene["cards"]]).reshape(-1, 4),
                    [c["label"] for c in scene["cards"]], scene["image"], series="visible", enhance="none")
        # match_cards zwraca najpierw karty z anotacji, w ich kolejności
        for name in LABELS:
            mine = [r for r in found if r["system"] == name]
            for row, card in zip(mine, scene["cards"]):
                row["level"] = card["visible"]
        rows += found
    pd.DataFrame(rows).to_csv(OUT / "stress.csv", index=False)


def enhance() -> None:
    """Czy CLAHE albo balans bieli psuje karty na niezmienionych zdjęciach testowych."""
    once(OUT / "enhance.csv")
    models, rows = systems(), []
    for split in ("test", "test_angle", "test_overlap"):
        for sample in load_annotated(SCENES, split):
            image = read_image(sample.path)
            gt = sample.boxes_xyxy(image.shape[1], image.shape[0])
            for name, function in ENHANCEMENTS.items():
                rows += run(models, function(image), gt, sample.cards, sample.path.name, enhance=name)
    pd.DataFrame(rows).to_csv(OUT / "enhance.csv", index=False)


def measure_time(repeats: int = 5, per_group: int = 6) -> None:
    samples: dict[str, list] = {"1": [], "2": [], "5": [], "9-10": []}
    for split in ("test", "test_angle"):
        for s in load_annotated(SCENES, split):
            group = "9-10" if len(s.cards) in (9, 10) else str(len(s.cards))
            if len(samples.get(group, [None] * per_group)) < per_group:
                samples[group].append(s)
    images = [(g, len(s.cards), read_image(s.path)) for g, part in samples.items() for s in part]
    rows = []
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        models = systems(device)
        for name in ("retrained", "one_stage"):   # obecny ma tę samą budowę co douczony
            for _, _, image in images[:10]:
                models[name].process(image)
            for _ in range(repeats):
                for group, cards, image in images:
                    start = time.perf_counter()
                    models[name].process(image)
                    rows.append({"system": name, "device": device, "group": group, "cards": cards,
                                 "ms": (time.perf_counter() - start) * 1000})
    t = pd.DataFrame(rows)
    fits = []
    for (name, device), part in t.groupby(["system", "device"]):
        slope, base = np.polyfit(part["cards"], part["ms"], 1)
        fits.append({"system": name, "device": device, "ms_per_card": slope, "base_ms": base})
    medians = t.groupby(["system", "device", "group"])["ms"].agg(["median", "count"]).reset_index()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "time.json").write_text(json.dumps(
        {"images": len(images), "repeats": repeats, "medians": medians.to_dict("records"), "fits": fits}, indent=2),
        encoding="utf-8")
    print(medians.round(1).to_string(index=False), "\n", pd.DataFrame(fits).round(2).to_string(index=False))


def summary_row(rows: pd.DataFrame, **info) -> dict:
    s = e2e_summary(records(rows))
    low, high = s.pop("accuracy_ci95")
    found = rows[rows["true"].notna() & rows["pred"].notna()]
    ranks = found["true"].str[:-1] == found["pred"].str[:-1]
    suits = found["true"].str[-1] == found["pred"].str[-1]
    return {**info, "cards": s["cards"], "accuracy": s["accuracy"], "ci_low": low, "ci_high": high,
            **{k: s[k] for k in ("correct", "wrong", "rejected", "missed")},
            "recall": len(found) / s["cards"], "class_accuracy": (ranks & suits).mean(),
            "rank_accuracy": ranks.mean(), "suit_accuracy": suits.mean()}


def real_tables() -> pd.DataFrame:
    cards = real_cards()
    whole = cards["true"].notna() & ~cards["covered"]
    covered = cards["true"].notna() & cards["covered"]
    groups = [("światło", n, cards["session"].eq(s) & whole) for n, s in
              (("lampa (S01)", "S01"), ("flesz (S02)", "S02"), ("przyciemnione (S04)", "S04"))]
    groups += [("tło", n, cards["session"].eq(s) & whole) for n, s in
               (("ciemne (S01)", "S01"), ("jasne (S05)", "S05"), ("wzorzyste (S06)", "S06"))]
    edges = (0, 15, 30, 45, 90)
    groups += [("kąt", f"{a}-{b}°" if b < 90 else ">45°", whole & cards["view_angle"].between(a, b, inclusive="right"))
               for a, b in zip(edges, edges[1:])]
    apart = whole & ~cards["session"].isin(["S11", "S17"])
    groups += [("liczba kart", n, apart & cards["n_cards"].between(a, b)) for n, a, b in
               (("1-2", 1, 2), ("5", 5, 5), ("8-10", 8, 10))]
    groups += [("zasłonięte", "S11", covered & cards["session"].eq("S11")),
               ("zasłonięte", "S17", covered & cards["session"].eq("S17"))]
    return pd.DataFrame([summary_row(cards[mask & (cards["system"] == name)], group=group, value=value, system=name)
                         for group, value, mask in groups for name in LABELS])


def stress_table() -> pd.DataFrame:
    rows = pd.read_csv(OUT / "stress.csv")
    table = []
    for (series, method), part in rows[rows["series"].isin(["dark", "warm", "cold", "tilt"])].groupby(
            ["series", "enhance"], sort=False):
        base = rows[(rows["series"] == "original") & (rows["enhance"] == method)]
        for level, data in [(0, base), *part.groupby("level")]:
            table += [summary_row(data[data["system"] == n], series=series, enhance=method, level=level, system=n)
                      for n in LABELS]
    scenes = rows[(rows["series"] == "visible") & rows["true"].notna()]
    for high in VISIBLE:
        part = scenes[(scenes["level"] > high - 0.1 + 1e-9) & (scenes["level"] <= high + 1e-9)]
        if part.empty:
            continue
        table += [summary_row(part[part["system"] == n], series="visible", enhance="none",
                              level=round(100 * high), system=n) for n in LABELS]
    return pd.DataFrame(table)


def limit_table(table: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (series, method, name), part in table.groupby(["series", "enhance", "system"], sort=False):
        out.append({"series": series, "enhance": method, "system": name,
                    "limit": first_level(part["level"], part["accuracy"], MIN_CORRECT),
                    "wrong_from": first_level(part["level"], part["wrong"] / part["cards"], MAX_WRONG, below=False)})
    return pd.DataFrame(out)


def enhance_table() -> pd.DataFrame:
    """Karty poprawne bez poprawiania zdjęcia, a z nim już nie, i odwrotnie."""
    def correct(rows: pd.DataFrame) -> pd.Series:
        rows = rows[rows["true"].notna()]
        return ((rows["pred"] == rows["true"]) & (rows["status"] == "pewna")).set_axis(
            pd.MultiIndex.from_frame(rows[["file", "true"]]))

    before, after, out = real_cards(), pd.read_csv(OUT / "enhance.csv"), []
    for method in ENHANCEMENTS:
        for name in LABELS:
            a = correct(before[before["system"] == name])
            b = correct(after[(after["system"] == name) & (after["enhance"] == method)]).reindex(a.index)
            if b.isna().any():
                raise RuntimeError("Inne karty niż w E6b")
            out.append({"enhance": method, "system": name, "cards": len(a), "correct_before": int(a.sum()),
                        "correct_after": int(b.sum()), "lost": int((a & ~b.astype(bool)).sum()),
                        "gained": int((~a & b.astype(bool)).sum())})
    return pd.DataFrame(out)


def report() -> None:
    table = stress_table()
    tables = {"zdjecia": real_tables(), "poziomy": table, "granice": limit_table(table),
              "poprawianie": enhance_table()}
    (OUT / "tables").mkdir(exist_ok=True)
    columns = ["accuracy", "wrong", "rejected", "missed", "recall", "class_accuracy", "rank_accuracy", "suit_accuracy"]
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.max_rows", 300):
        for name, t in tables.items():
            t.to_csv(OUT / "tables" / f"{name}.csv", index=False)
            print(t.drop(columns=[c for c in ("ci_low", "ci_high") if c in t]).round(3).to_string(index=False), "\n")
    plain = table[table["enhance"] == "none"]

    def panel(series: str) -> dict:
        part = plain[plain["series"] == series]
        levels = list(dict.fromkeys(part["level"]))
        names = [f"{v:g}".replace(".", ",") if v else "oryginał" for v in levels]
        if series == "visible":   # poziom to górny koniec przedziału
            names = [f"{v - 10:.0f}–{v:.0f}" for v in levels]
        return {"label": SERIES[series], "levels": names,
                "values": [(100 * part[part["system"] == n]["accuracy"]).tolist() for n in LABELS]}

    names = list(LABELS.values())
    ylabel = "pewne i poprawne [%]"
    for file, series in (("swiatlo", ("dark", "warm", "cold")), ("kat", ("tilt",)), ("zasloniecie", ("visible",))):
        plots.levels([panel(s) for s in series], names, ylabel, 100 * MIN_CORRECT, OUT / "plots" / file)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("part", choices=("check", "stress", "enhance", "time", "report"))
    args = parser.parse_args(argv)
    {"check": check, "stress": stress, "enhance": enhance, "time": measure_time, "report": report}[args.part]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
