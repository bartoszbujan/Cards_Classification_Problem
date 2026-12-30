"""Ewaluacja wytrenowanego klasyfikatora na wybranym podziale (F4-T11).

Wyniki trafiają do katalogu przebiegu: metryki z sekcji 10.2, tabela dla każdej karty,
predykcje dla każdego obrazu, macierze pomyłek i plansza przykładowych błędów.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from cardvision.classification.dataset import CardDataset
from cardvision.classification.models import build_model, card_log_probs
from cardvision.classification.train import eval_transform
from cardvision.evaluation import confusion as cf
from cardvision.evaluation.metrics_cls import classification_summary, per_class
from cardvision.labels import CARDS, card_display
from cardvision.utils.experiment import REPO_ROOT


def _repo_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def load_run_model(run_dir: str | Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    """Model z ``weights/best.pt`` i konfiguracja przebiegu."""
    run_dir = Path(run_dir)
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    model_cfg = dict(cfg["model"])
    if "pretrained" in model_cfg:
        model_cfg["pretrained"] = False   # wagi i tak nadpisze punkt kontrolny
    model = build_model(model_cfg)
    state = torch.load(run_dir / "weights" / "best.pt", map_location=device)
    model.load_state_dict(state["model"])
    return model.to(device).eval(), cfg


@torch.no_grad()
def collect_predictions(model: torch.nn.Module, loader: DataLoader, device: torch.device
                        ) -> np.ndarray:
    """Log-prawdopodobieństwa 52 kart ``[N, 52]`` w kolejności zbioru."""
    model.eval()
    out = []
    for x, _ in loader:
        logits = model(x.to(device, non_blocking=True))
        if isinstance(logits, tuple):
            out.append(card_log_probs(*logits).cpu())
        else:
            out.append(torch.log_softmax(logits.float(), dim=1).cpu())
    return torch.cat(out).numpy()


def error_grid(ds: CardDataset, rows: pd.DataFrame, path: Path, cols: int = 8) -> Path | None:
    """Plansza błędnie sklasyfikowanych obrazów z podpisem prawda -> predykcja (pewność)."""
    import cv2
    if rows.empty:
        return None
    tiles = []
    for idx, r in rows.iterrows():
        img = ds.load_image(int(idx))[:, :, ::-1]
        h, w = img.shape[:2]
        tile = np.full((h + 22, w, 3), 255, np.uint8)
        tile[:h] = img
        cv2.putText(tile, f"{r.true} > {r.pred} {r.confidence:.2f}", (3, h + 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(tile)
    h, w = tiles[0].shape[:2]
    n_rows = -(-len(tiles) // cols)
    grid = np.full((n_rows * (h + 4) + 4, cols * (w + 4) + 4, 3), 200, np.uint8)
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        grid[4 + r * (h + 4):4 + r * (h + 4) + h, 4 + c * (w + 4):4 + c * (w + 4) + w] = t
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(path.suffix, grid)[1].tofile(path)
    return path


def score_split(run_dir: str | Path, split: str, device: torch.device | None = None,
                batch_size: int = 128, split_file: str | Path | None = None
                ) -> tuple[np.ndarray, CardDataset]:
    """Log-prawdopodobieństwa ``[N, 52]`` modelu z przebiegu i zbiór, na którym je policzono."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_run_model(run_dir, device)
    inp = cfg.get("input") or {}
    ds = CardDataset(_repo_path(split_file or cfg["data"]["split_file"]), split, target="card",
                     size=tuple(inp.get("size", (160, 224))),
                     resize_mode=inp.get("resize_mode", "resize"),
                     normalization=inp.get("normalization", "imagenet"),
                     # symulacja dotyczy zbioru z konfiguracji, inne podziały mają gotowe wycinki
                     **({} if split_file else eval_transform(cfg)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return collect_predictions(model, loader, device), ds


def eval_name(split: str, split_file: str | Path | None = None) -> str:
    """Nazwa wyników w katalogu przebiegu: ``val``, ``test``, a dla innego zbioru ``own_test``."""
    return f"{Path(split_file).stem.split('_')[0]}_{split}" if split_file else split


def evaluate_run(run_dir: str | Path, split: str = "val", device: torch.device | None = None,
                 batch_size: int = 128, max_errors: int = 48,
                 split_file: str | Path | None = None, plots: bool = True) -> dict[str, Any]:
    """Pełna ewaluacja przebiegu na podziale ``split``; zwraca podsumowanie metryk.

    ``split_file`` zastępuje plik podziału z konfiguracji przebiegu. Nazwa wyników dostaje wtedy
    przedrostek zbioru (``own_crops_v1.json``, ``test`` -> ``own_test``), żeby nie nadpisać
    wyników na zbiorze, na którym model był uczony.

    ``plots=False`` pomija wykresy (ok. 1,3 MB na podział) - w siatkach przebiegów wystarczą
    predykcje w CSV, z których macierze pomyłek można policzyć później.
    """
    run_dir = Path(run_dir)
    scores, ds = score_split(run_dir, split, device, batch_size, split_file)
    y_true = np.array(ds.labels)
    y_pred = scores.argmax(1)
    summary = classification_summary(y_true, y_pred, scores)
    card_cm = cf.card_confusion(y_true, y_pred)
    summary["top_confusions"] = [
        {"true": t, "pred": p, "count": c} for t, p, c in cf.top_confusions(card_cm, CARDS, 15)]
    split = eval_name(split, split_file)
    summary["split"] = split
    if split_file:
        summary["split_file"] = Path(split_file).name

    metrics, plots_dir = run_dir / "metrics", run_dir / "plots"
    metrics.mkdir(exist_ok=True)
    (metrics / f"eval_{split}.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    per_class(y_true, y_pred).to_csv(metrics / f"per_class_{split}.csv", index=False)

    probs = np.exp(scores)
    preds = pd.DataFrame({
        "file": [str(Path(f).relative_to(ds.root).as_posix()) for f in ds.files],
        "true": [CARDS[i] for i in y_true], "pred": [CARDS[i] for i in y_pred],
        "confidence": probs.max(1).round(4),
        "p_true": probs[np.arange(len(y_true)), y_true].round(4)})
    preds.to_csv(metrics / f"predictions_{split}.csv", index=False)

    if not plots:
        return summary
    cf.plot_confusion(card_cm, cf.CARD_LABELS, plots_dir / f"confusion_cards_{split}.png",
                      title=f"Macierz pomyłek - karty ({split})", normalize=True)
    cf.plot_confusion(cf.rank_confusion(y_true, y_pred), cf.RANK_LABELS,
                      plots_dir / f"confusion_ranks_{split}.png", title=f"Figura ({split})")
    cf.plot_confusion(cf.suit_confusion(y_true, y_pred), cf.SUIT_LABELS,
                      plots_dir / f"confusion_suits_{split}.png", title=f"Kolor ({split})")
    errors = preds[preds.true != preds.pred].sort_values("confidence", ascending=False)
    error_grid(ds, errors.head(max_errors), plots_dir / f"errors_{split}.png")
    return summary


def describe(summary: dict[str, Any]) -> str:
    """Krótki opis wyników do konsoli."""
    lines = [f"{summary['split']}: n = {summary['n']}"]
    for key in ("accuracy", "macro_f1", "top3_accuracy", "rank_accuracy", "suit_accuracy",
                "color_accuracy"):
        lines.append(f"  {key:15s} {summary[key]:.4f}")
    lines.append(f"  pomyłki koloru: {summary['suit_errors']} (w obrębie barwy "
                 f"{summary['same_color']}, poprzez barwę {summary['cross_color']})")
    lines.append("  najczęstsze pomyłki: " + ", ".join(
        f"{card_display(c['true'])}→{card_display(c['pred'])} ×{c['count']}"
        for c in summary["top_confusions"][:10]))
    return "\n".join(lines)
