"""Konfiguracja systemu: wczytanie YAML, walidacja i budowa pipeline'u (F6-T3).

Detektor i klasyfikator wybierane są po nazwie, więc wariant eksperymentu to zmiana
pliku YAML, a nie kodu. Ścieżki względne liczone są od katalogu repozytorium.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import yaml

from cardvision.classification.base import TorchCardClassifier
from cardvision.classification.models import MODELS
from cardvision.detection.contour import ContourConfig, ContourDetector
from cardvision.detection.yolo import YoloConfig, YoloDetector
from cardvision.geometry.corners import CornerConfig
from cardvision.geometry.rectify import RectifyConfig
from cardvision.geometry.segment import SegmentConfig
from cardvision.pipeline.card_pipeline import CardPipeline, DecisionConfig, PipelineConfig
from cardvision.pipeline.checks import CheckConfig
from cardvision.preprocessing.quality import QualityConfig
from cardvision.utils.experiment import REPO_ROOT

# nazwa -> (klasa konfiguracji, klasa detektora); parametry w configs/detector/<nazwa>.yaml
DETECTORS = {"contour": (ContourConfig, ContourDetector), "yolo": (YoloConfig, YoloDetector),
             "yolo_corners": (YoloConfig, YoloDetector)}


class ConfigError(ValueError):
    """Błąd w pliku konfiguracji; komunikat wskazuje sekcję."""


@dataclass(frozen=True)
class SystemConfig:
    detector: str
    detector_config: ContourConfig | YoloConfig
    classifier: str
    classifier_weights: str
    temperature: float
    device: str | None
    pipeline: PipelineConfig


def _repo_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def _section(data: Any, where: str, required: tuple[str, ...] = (),
             optional: tuple[str, ...] = ()) -> dict[str, Any]:
    """Sprawdza, że sekcja jest słownikiem ze znanymi kluczami."""
    data = {} if data is None else data
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: oczekiwano sekcji z kluczami, jest {data!r}")
    unknown = set(data) - set(required) - set(optional)
    if unknown:
        raise ConfigError(f"{where}: nieznane klucze {sorted(map(str, unknown))}; "
                          f"dozwolone: {sorted(required + optional)}")
    missing = [key for key in required if data.get(key) is None]
    if missing:
        raise ConfigError(f"{where}: brak wymaganych kluczy {missing}")
    return data


def _build(factory, data: Any, where: str):
    """Buduje obiekt konfiguracji; błąd klucza lub wartości dostaje nazwę sekcji."""
    if data is not None and not isinstance(data, dict):
        raise ConfigError(f"{where}: oczekiwano sekcji z kluczami, jest {data!r}")
    try:
        return factory(data or {})
    except (TypeError, ValueError, AttributeError) as e:
        raise ConfigError(f"{where}: {e}") from e


def _read_yaml(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"Brak pliku konfiguracji: {path}")
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: niepoprawny YAML: {e}") from e


def _choose(name: Any, known, where: str) -> str:
    if name not in known:
        raise ConfigError(f"{where}: nieznana nazwa {name!r}; dostępne: {sorted(known)}")
    return name


def parse_config(data: Any) -> SystemConfig:
    """Waliduje wczytany YAML; nie wczytuje wag, więc działa też bez pobranych modeli."""
    data = _section(data, "konfiguracja", required=("detector", "classifier"),
                    optional=("device", "top_k", "geometry", "quality", "checks", "decision"))
    device = data.get("device")
    if device is not None and not isinstance(device, str):
        raise ConfigError(f"device: oczekiwano nazwy urządzenia, np. cpu, jest {device!r}")

    det = _section(data["detector"], "detector", required=("name",), optional=("config",))
    det_name = _choose(det["name"], DETECTORS, "detector.name")
    det_path = _repo_path(det.get("config") or f"configs/detector/{det_name}.yaml")
    det_config = _build(DETECTORS[det_name][0].from_dict, _read_yaml(det_path), str(det_path))
    if device is not None and isinstance(det_config, YoloConfig):
        det_config = replace(det_config, device=device)

    clf = _section(data["classifier"], "classifier", required=("name", "weights"),
                   optional=("temperature",))
    clf_name = _choose(clf["name"], MODELS, "classifier.name")
    temperature = clf.get("temperature", 1.0)
    if (isinstance(temperature, bool) or not isinstance(temperature, (int, float))
            or not 0 < temperature < float("inf")):
        raise ConfigError(f"classifier.temperature: oczekiwano liczby > 0, jest {temperature!r}")

    geo = _section(data.get("geometry"), "geometry",
                   optional=("enabled", "segment", "corners", "rectify"))
    enabled = geo.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigError(f"geometry.enabled: oczekiwano true albo false, jest {enabled!r}")
    top_k = data.get("top_k", PipelineConfig.top_k)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ConfigError(f"top_k: oczekiwano liczby całkowitej >= 1, jest {top_k!r}")

    decision = (None if data.get("decision") is None else
                _build(lambda d: DecisionConfig(**d), data["decision"], "decision"))
    if decision is not None and top_k < 2:
        raise ConfigError(f"top_k: przy ustawionym decision musi być >= 2, jest {top_k}")

    pipeline = PipelineConfig(
        rectify_enabled=enabled, top_k=top_k,
        segment=_build(SegmentConfig.from_dict, geo.get("segment"), "geometry.segment"),
        corners=_build(lambda d: CornerConfig(**d), geo.get("corners"), "geometry.corners"),
        rectify=_build(RectifyConfig.from_dict, geo.get("rectify"), "geometry.rectify"),
        quality=_build(lambda d: QualityConfig(**d), data.get("quality"), "quality"),
        checks=_build(lambda d: CheckConfig(**d), data.get("checks"), "checks"),
        decision=decision)
    return SystemConfig(det_name, det_config, clf_name, str(clf["weights"]),
                        float(temperature), device, pipeline)


def load_config(path: str | Path) -> SystemConfig:
    return parse_config(_read_yaml(_repo_path(path)))


def build_pipeline(config: SystemConfig) -> CardPipeline:
    """Wczytuje wagi i składa gotowy pipeline."""
    classifier = TorchCardClassifier(config.classifier_weights, config.device,
                                     config.temperature)
    if classifier.architecture != config.classifier:
        raise ConfigError(f"classifier.name: podano {config.classifier!r}, a wagi "
                          f"{config.classifier_weights} są dla {classifier.architecture!r}")
    detector = DETECTORS[config.detector][1](config.detector_config)
    return CardPipeline(detector, classifier, config.pipeline)
