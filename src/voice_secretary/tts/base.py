"""Interface commune des modèles Text-to-Speech (§2.2)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class TTSModel(ABC):
    """Tout modèle TTS (MMS, VITS scratch, replis) implémente cette interface."""

    name: str = "tts-abstract"

    def __init__(self, model_name: str | None = None) -> None:
        if model_name:
            self.name = model_name

    @abstractmethod
    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        """Renvoie (signal mono float32 dans [-1, 1], fréquence d'échantillonnage en Hz)."""

    @staticmethod
    def validate_text(text: str) -> str:
        """Contrôle commun : texte non vide après suppression des espaces."""
        cleaned = (text or "").strip()
        if not cleaned:
            raise ValueError("Texte à synthétiser vide.")
        return cleaned
