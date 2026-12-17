"""Ressources du PC (8 Go de RAM, 2 cœurs) : mémoire disponible, threads de calcul, fichiers audio reçus.

Principe : refuser proprement une opération plutôt que saturer la RAM ou le processeur.
"""

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from pathlib import Path


class InsufficientMemory(RuntimeError):
    """RAM disponible insuffisante pour charger un modèle sans recourir au fichier d'échange."""


class AudioRejected(ValueError):
    """Fichier audio refusé AVANT décodage (taille, durée, format)."""


def available_gb() -> float:
    import psutil

    return psutil.virtual_memory().available / 1e9


def process_rss_gb() -> float:
    import psutil

    return psutil.Process().memory_info().rss / 1e9


def require_memory(need_gb: float, margin_gb: float, available=available_gb) -> None:
    free = available()
    if free < need_gb + margin_gb:
        raise InsufficientMemory(
            f"RAM libre insuffisante : {free:.1f} Go disponibles, {need_gb:.1f} Go nécessaires "
            f"+ {margin_gb:.1f} Go de marge. Fermez des onglets ou applications, ou choisissez un modèle plus léger.")


def limit_threads(n: int) -> None:
    """Limite PyTorch (et les bibliothèques de calcul) à `n` threads, pour laisser Windows réactif."""
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, str(n))
    import torch

    if torch.get_num_threads() != n:
        torch.set_num_threads(n)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:            # déjà fixé (autorisé une seule fois par processus)
        pass


@dataclass(frozen=True)
class Settings:
    """Section `resources` de configs/config.yaml (valeurs par défaut si elle est absente)."""

    torch_threads: int = 2
    ram_margin_gb: float = 0.8
    max_heavy_models: int = 1
    light_model_gb: float = 0.3
    max_upload_mb: float = 15.0

    @classmethod
    def from_config(cls, config) -> "Settings":
        raw = (getattr(config, "raw", None) or {}).get("resources") or {}
        return cls(**{k: type(getattr(cls, k))(v) for k, v in raw.items() if k in cls.__dataclass_fields__})


def release() -> None:
    gc.collect()


@dataclass(frozen=True)
class AudioLimits:
    max_seconds: float = 30.0
    max_bytes: int = 15 * 1024 * 1024
    max_channels: int = 2
    min_rate: int = 8000
    max_rate: int = 96000


def read_audio_file(path: str | Path, limits: AudioLimits = AudioLimits()):
    """Vérifie taille puis EN-TÊTE (durée, canaux, fréquence) avant de décoder ; renvoie (signal float32, sr)."""
    import soundfile as sf

    path = Path(path)
    size = path.stat().st_size
    if size > limits.max_bytes:
        raise AudioRejected(f"Fichier de {size / 1e6:.1f} Mo : maximum {limits.max_bytes / 1e6:.0f} Mo.")
    try:
        info = sf.info(str(path))                      # lit l'en-tête seulement
    except Exception:                                  # format non lisible sans ffmpeg : refus, pas de conversion
        raise AudioRejected("Format audio non pris en charge (WAV, FLAC, OGG ou MP3).") from None
    if not (limits.min_rate <= info.samplerate <= limits.max_rate) or not 1 <= info.channels <= limits.max_channels:
        raise AudioRejected(f"Audio inattendu : {info.samplerate} Hz, {info.channels} canaux.")
    if info.frames <= 0 or info.duration > limits.max_seconds:
        raise AudioRejected(f"Message de {info.duration:.0f} s : maximum {limits.max_seconds:.0f} s.")
    data, sr = sf.read(str(path), dtype="float32", always_2d=False,
                       frames=int(limits.max_seconds * info.samplerate) + 1)
    return data, sr
