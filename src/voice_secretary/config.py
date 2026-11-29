"""Chargement de la configuration du projet (configs/config.yaml)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

_REQUIRED_SECTIONS = ("project", "models", "audio", "paths", "logging")
_REQUIRED_MODELS = ("stt", "nlu", "tts")


class ConfigError(ValueError):
    """Configuration absente, incomplète ou invalide."""


@dataclass(frozen=True)
class Config:
    """Vue typée de la configuration. `raw` garde le dictionnaire complet."""

    language: str
    seed: int
    stt_model: str
    nlu_model: str
    tts_model: str
    stt_sample_rate: int
    max_input_seconds: float
    data_dir: Path
    models_dir: Path
    logs_dir: Path
    orders_db: Path
    session_log_name: str
    raw: dict[str, Any]


def _resolve(path_str: str, root: Path) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else root / path


def load_config(path: str | Path | None = None, root: Path = PROJECT_ROOT) -> Config:
    """Lit et valide le fichier YAML. Les chemins relatifs sont résolus depuis `root`."""
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    if not config_path.is_file():
        raise ConfigError(f"Fichier de configuration introuvable : {config_path}")

    with config_path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    if not isinstance(raw, dict):
        raise ConfigError("La configuration doit être un dictionnaire YAML.")

    missing = [s for s in _REQUIRED_SECTIONS if s not in raw]
    if missing:
        raise ConfigError(f"Sections manquantes dans la configuration : {missing}")
    missing_models = [m for m in _REQUIRED_MODELS if not raw["models"].get(m)]
    if missing_models:
        raise ConfigError(f"Modèles non définis dans `models` : {missing_models}")

    language = raw["project"].get("language")
    if language != "fr":
        raise ConfigError(f"Le projet fonctionne en français uniquement (language={language!r}).")

    sample_rate = int(raw["audio"]["stt_sample_rate"])
    if sample_rate <= 0:
        raise ConfigError("`audio.stt_sample_rate` doit être positif.")

    paths = raw["paths"]
    return Config(
        language=language,
        seed=int(raw["project"]["seed"]),
        stt_model=raw["models"]["stt"],
        nlu_model=raw["models"]["nlu"],
        tts_model=raw["models"]["tts"],
        stt_sample_rate=sample_rate,
        max_input_seconds=float(raw["audio"]["max_input_seconds"]),
        data_dir=_resolve(paths["data_dir"], root),
        models_dir=_resolve(paths["models_dir"], root),
        logs_dir=_resolve(paths["logs_dir"], root),
        orders_db=_resolve(paths["orders_db"], root),
        session_log_name=raw["logging"]["session_log_name"],
        raw=raw,
    )
