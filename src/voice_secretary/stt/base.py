"""Interface commune des modèles Speech-to-Text (§2.2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class STTResult:
    """Transcription d'un message vocal."""

    text: str
    audio_duration_s: float   # durée de l'audio d'entrée
    model_name: str


class STTModel(ABC):
    """Tout modèle STT (Whisper, scratch…) implémente cette interface."""

    #: nom du modèle dans le registre
    name: str = "stt-abstract"
    #: fréquence d'échantillonnage attendue en entrée
    sample_rate: int = 16000

    def __init__(self, model_name: str | None = None) -> None:
        if model_name:
            self.name = model_name

    @abstractmethod
    def transcribe(self, audio: np.ndarray, sr: int) -> STTResult:
        """Transcrit un signal mono (float32, valeurs dans [-1, 1]) échantillonné à `sr` Hz."""

    @staticmethod
    def validate_audio(audio: np.ndarray, sr: int) -> np.ndarray:
        """Contrôles communs : signal non vide, mono, fréquence positive. Renvoie un float32 1-D."""
        if sr <= 0:
            raise ValueError(f"Fréquence d'échantillonnage invalide : {sr}")
        signal = np.asarray(audio, dtype=np.float32)
        if signal.ndim == 2:
            # (n, canaux) ou (canaux, n) → moyenne des canaux
            channel_axis = 1 if signal.shape[1] < signal.shape[0] else 0
            signal = signal.mean(axis=channel_axis)
        if signal.ndim != 1:
            raise ValueError(f"Signal audio de dimension inattendue : {signal.shape}")
        if signal.size == 0:
            raise ValueError("Signal audio vide.")
        return signal
