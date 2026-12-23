"""Wspólny interfejs klasyfikatorów kart i opakowanie wytrenowanego modelu (F6-T2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from cardvision.classification.models import build_model, card_log_probs
from cardvision.labels import NUM_CLASSES
from cardvision.preprocessing.basic import PreprocessConfig, preprocess
from cardvision.utils.experiment import REPO_ROOT


class CardClassifier(ABC):
    """Klasyfikator wycinków kart.

    Wejście: lista wycinków BGR uint8 (H, W, 3), dowolnych rozmiarów.
    Wyjście: prawdopodobieństwa ``[N, 52]`` w kolejności klas z ``labels.py``.
    Preprocessing należy do klasyfikatora, bo musi być taki jak w jego treningu.
    """

    name: str = "base"

    @abstractmethod
    def _predict(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """Właściwa klasyfikacja niepustej listy wycinków."""

    def predict(self, images: Sequence[np.ndarray]) -> np.ndarray:
        for image in images:
            if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
                raise ValueError(
                    f"Oczekiwano obrazu BGR uint8 (H, W, 3), jest {image.shape} {image.dtype}"
                )
        if len(images) == 0:
            return np.zeros((0, NUM_CLASSES), np.float32)
        probs = self._predict(images)
        if probs.shape != (len(images), NUM_CLASSES):
            raise ValueError(f"Oczekiwano wyniku ({len(images)}, {NUM_CLASSES}), jest {probs.shape}")
        return probs


class TorchCardClassifier(CardClassifier):
    """Model z punktu kontrolnego treningu; architektura i preprocessing z zapisanej w nim konfiguracji.

    ``temperature`` pochodzi z kalibracji tych samych wag (F8-T2); 1 oznacza surowy softmax.
    """

    name = "torch"

    def __init__(self, weights: str | Path, device: str | None = None, temperature: float = 1.0):
        if not 0 < temperature < float("inf"):
            raise ValueError(f"Temperatura musi być dodatnia, jest {temperature}")
        self.temperature = float(temperature)
        path = Path(weights)
        path = path if path.is_absolute() else REPO_ROOT / path
        if not path.is_file():
            raise FileNotFoundError(f"Brak wag klasyfikatora: {path}. "
                                    "Pobranie: python scripts/download_models.py")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        state = torch.load(path, map_location=self.device)
        cfg = state["config"]

        model_cfg = dict(cfg["model"])
        self.architecture: str = model_cfg["name"]
        if "pretrained" in model_cfg:
            model_cfg["pretrained"] = False   # wagi i tak nadpisze punkt kontrolny
        self.model = build_model(model_cfg)
        self.model.load_state_dict(state["model"])
        self.model.to(self.device).eval()

        inp = cfg.get("input") or {}
        # wartości domyślne jak w CardDataset
        self.preprocessing = PreprocessConfig(
            size=tuple(inp.get("size", (160, 224))), mode=inp.get("resize_mode", "resize"),
            normalization=inp.get("normalization", "imagenet"))

    def to_tensor(self, images: Sequence[np.ndarray]) -> torch.Tensor:
        batch = [preprocess(image, self.preprocessing)[0].transpose(2, 0, 1) for image in images]
        return torch.from_numpy(np.stack(batch))

    @torch.inference_mode()
    def _predict(self, images: Sequence[np.ndarray]) -> np.ndarray:
        out = self.model(self.to_tensor(images).to(self.device))
        log_probs = (card_log_probs(*out) if isinstance(out, tuple)
                     else torch.log_softmax(out.float(), dim=1))
        return torch.softmax(log_probs / self.temperature, dim=1).cpu().numpy()
