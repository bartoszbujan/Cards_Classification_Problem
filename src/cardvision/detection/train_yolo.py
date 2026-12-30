"""Trening detektora YOLO z pliku konfiguracji (F5-T5).

Ultralytics prowadzi sam trening; ten moduł dokłada to, czego biblioteka nie robi
w sposób zgodny z resztą projektu: katalog przebiegu z konfiguracją i środowiskiem
(F1-T9), zbiór łączący dane rzeczywiste i syntetyczne, kontrolę wersji pakietu
i podsumowanie metryk w jednym pliku.
"""

from __future__ import annotations

import csv
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

import yaml

from cardvision.labels import CARDS
from cardvision.utils.experiment import REPO_ROOT, start_run
from cardvision.utils.seed import set_seed

log = logging.getLogger(__name__)

# data.classes w konfiguracji: jedna klasa (domyślnie) albo 52 karty w detektorze jednoetapowym (E6)
CLASS_SETS = {"card": ["card"], "cards": list(CARDS)}
PRETRAINED_DIR = REPO_ROOT / "models" / "pretrained"
# wykresy Ultralytics kopiowane do plots/ (reszta zostaje w podkatalogu ultralytics/)
PLOTS = ("results.png", "BoxPR_curve.png", "BoxF1_curve.png", "confusion_matrix.png", "labels.jpg")


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def check_version(cfg: dict[str, Any]) -> str:
    """Zainstalowana wersja Ultralytics musi być tą z konfiguracji (porównywalność przebiegów)."""
    import ultralytics

    expected = str(cfg["model"]["ultralytics_version"])
    if ultralytics.__version__ != expected:
        raise RuntimeError(f"Ultralytics {ultralytics.__version__}, konfiguracja wymaga {expected}")
    return expected


def write_dataset_yaml(cfg: dict[str, Any], out_dir: Path) -> Path:
    """``dataset.yaml`` dla Ultralytics: train = rzeczywiste + syntetyczne, val/test = rzeczywiste.

    Ścieżki bezwzględne, bo względne Ultralytics rozwiązuje wobec własnego ``datasets_dir``.
    """
    real = _resolve(cfg["data"]["real"])
    train = [real / "images" / "train"]
    for synth in cfg["data"].get("synthetic") or []:
        train.append(_resolve(synth) / "images")
    # narożniki mają tylko sceny syntetyczne, więc walidacja detektora z narożnikami
    # potrzebuje osobnych scen (F7-T12)
    val = [real / "images" / "val"]
    val += [_resolve(d) / "images" for d in cfg["data"].get("val_synthetic") or []]
    for d in train + val + [real / "images" / "test"]:
        if not d.is_dir():
            raise FileNotFoundError(f"Brak katalogu danych: {d}")
    kind = cfg["data"].get("classes", "card")
    if kind not in CLASS_SETS:
        raise ValueError(f"data.classes: {kind!r}, dozwolone: {sorted(CLASS_SETS)}")
    names = CLASS_SETS[kind]
    data = {
        "train": [d.as_posix() for d in train],
        "val": [d.as_posix() for d in val] if len(val) > 1 else val[0].as_posix(),
        "test": (real / "images" / "test").as_posix(),
        "nc": len(names),
        "names": names,
    }
    if "keypoints" in cfg:
        data["kpt_shape"] = list(cfg["keypoints"]["shape"])
        data["kpt_oks_sigmas"] = [float(cfg["keypoints"]["sigma"])] * data["kpt_shape"][0]
    path = out_dir / "dataset.yaml"
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)
    return path


def build_albumentations(specs: list[dict] | None) -> list | None:
    """Lista przekształceń albumentations z konfiguracji; None = domyślne Ultralytics."""
    if specs is None:
        return None
    import albumentations as A

    transforms = []
    for spec in specs:
        spec = dict(spec)
        name = spec.pop("name")
        if not hasattr(A, name):
            raise ValueError(f"Nieznane przekształcenie albumentations: {name}")
        transforms.append(getattr(A, name)(**spec))
    return transforms


def pretrained_path(weights: str) -> Path:
    """Wagi startowe w ``models/pretrained/``; Ultralytics pobiera je tam, jeśli ich brak."""
    p = Path(weights)
    if p.is_absolute() or p.parent != Path("."):
        return _resolve(p)
    PRETRAINED_DIR.mkdir(parents=True, exist_ok=True)
    return PRETRAINED_DIR / p.name


def read_results(csv_path: Path) -> list[dict[str, float]]:
    with csv_path.open(encoding="utf-8", newline="") as f:
        return [{k.strip(): float(v) for k, v in row.items()} for row in csv.DictReader(f)]


def summarize(rows: list[dict[str, float]]) -> dict[str, Any]:
    """Najlepsza epoka według fitness Ultralytics: mAP50-95 ramek, a z narożnikami suma obu mAP."""
    def fitness(r):
        return r["metrics/mAP50-95(B)"] + r.get("metrics/mAP50-95(P)", 0.0)

    best = max(rows, key=fitness)
    pose = {f"corners_{k}": best[f"metrics/{k}(P)"] for k in ("mAP50", "mAP50-95")
            if f"metrics/{k}(P)" in best}
    return {
        "epochs_run": len(rows),
        "best_epoch": int(best["epoch"]),
        "best_epoch_metrics": {
            "precision": best["metrics/precision(B)"],
            "recall": best["metrics/recall(B)"],
            "mAP50": best["metrics/mAP50(B)"],
            "mAP50-95": best["metrics/mAP50-95(B)"],
            **pose,
        },
    }


def train_run(cfg: dict[str, Any], experiment: str, variant: str, root: Path | None = None,
              device: str | None = None) -> tuple[Path, dict[str, Any]]:
    """Pełny przebieg: katalog w ``experiments/``, trening, walidacja najlepszych wag, podsumowanie."""
    from ultralytics import YOLO
    from ultralytics.utils import LOGGER as ULTRA_LOGGER

    version = check_version(cfg)
    seed = int(cfg["train"]["seed"])
    set_seed(seed)
    # ścieżka bezwzględna: dla względnego project Ultralytics dokleja własne runs/detect/
    run_dir = start_run(experiment, variant, seed, cfg, _resolve(root) if root else None).resolve()
    data_yaml = write_dataset_yaml(cfg, run_dir)

    handler = logging.FileHandler(run_dir / "train.log", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S"))
    for logger in (log, ULTRA_LOGGER):
        logger.addHandler(handler)
    try:
        log.info("Przebieg %s, Ultralytics %s", run_dir.name, version)
        model = YOLO(str(pretrained_path(cfg["model"]["weights"])))
        args = {**cfg["train"], **cfg.get("augment", {})}
        augmentations = build_albumentations(cfg.get("albumentations"))
        if augmentations is not None:
            args["augmentations"] = augmentations
        if device is not None:
            args["device"] = device

        start = time.perf_counter()
        model.train(data=str(data_yaml), project=str(run_dir), name="ultralytics", exist_ok=True, **args)
        train_time = time.perf_counter() - start

        ultra_dir = run_dir / "ultralytics"
        best = ultra_dir / "weights" / "best.pt"
        shutil.copy2(best, run_dir / "weights" / "best.pt")
        export = None
        if root is None:   # próby poza experiments/ nie trafiają do models/
            export = REPO_ROOT / "models" / "detector" / f"{run_dir.name}.pt"
            shutil.copy2(best, export)

        # walidacja najlepszych wag osobnym przebiegiem. Czasu inferencji z niej nie zapisuję:
        # przy 65 obrazach dominuje rozgrzewka CUDA (141 ms/obraz wobec 3,5 ms w trakcie
        # treningu) - czas mierzony jest osobno w F5-T9
        val = YOLO(str(best)).val(data=str(data_yaml), split="val", imgsz=cfg["train"]["imgsz"],
                                  batch=cfg["train"]["batch"], project=str(run_dir), name="val",
                                  exist_ok=True, plots=True)
        summary = summarize(read_results(ultra_dir / "results.csv"))
        summary.update({
            "train_time_s": round(train_time, 1),
            "val": {
                "precision": float(val.box.mp),
                "recall": float(val.box.mr),
                "mAP50": float(val.box.map50),
                "mAP50-95": float(val.box.map),
                **({"corners_mAP50": float(val.pose.map50), "corners_mAP50-95": float(val.pose.map)}
                   if "keypoints" in cfg else {}),
            },
            "weights": export.relative_to(REPO_ROOT).as_posix() if export else None,
        })
        shutil.copy2(ultra_dir / "results.csv", run_dir / "metrics" / "results.csv")
        (run_dir / "metrics" / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        for name in PLOTS:
            if (ultra_dir / name).exists():
                shutil.copy2(ultra_dir / name, run_dir / "plots" / name)
        log.info("Najlepsza epoka %d/%d; val: P %.4f R %.4f mAP50 %.4f mAP50-95 %.4f; czas %.0f s",
                 summary["best_epoch"], summary["epochs_run"], summary["val"]["precision"],
                 summary["val"]["recall"], summary["val"]["mAP50"], summary["val"]["mAP50-95"], train_time)
        return run_dir, summary
    finally:
        for logger in (log, ULTRA_LOGGER):
            logger.removeHandler(handler)
        handler.close()
