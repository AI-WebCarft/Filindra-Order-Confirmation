"""STT « from scratch » (CNN + BiLSTM + CTC) branché sur l'interface commune.

Le texte produit est en minuscules, sans ponctuation, nombres en lettres. Avant le dialogue, il est
converti comme celui des autres STT : les nombres dictés en lettres sont reconnus par le schéma
(« mille quarante-deux » → 1042) et par le NLU.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from voice_secretary.audio import resample
from voice_secretary.config import PROJECT_ROOT
from voice_secretary.stt.base import STTModel, STTResult
from voice_secretary.stt.scratch_model import greedy_decode, load_checkpoint

DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "stt_scratch"


class ScratchSTT(STTModel):
    name = "stt-scratch"
    sample_rate = 16000

    @staticmethod
    def is_ready(checkpoint: str | Path = DEFAULT_CHECKPOINT) -> bool:
        return (Path(checkpoint) / "model.pt").exists()

    def __init__(self, model_name: str | None = None, checkpoint: str | Path = DEFAULT_CHECKPOINT,
                 device: str = "cpu") -> None:
        super().__init__(model_name)
        checkpoint = Path(checkpoint)
        if not (checkpoint / "model.pt").exists():
            raise FileNotFoundError(f"Aucun modèle STT entraîné dans {checkpoint} (étape 7, notebook 04).")
        self.model, self.meta = load_checkpoint(checkpoint)
        self.device = device
        self.model.to(device)

    def transcribe(self, audio: np.ndarray, sr: int) -> STTResult:
        signal = self.validate_audio(audio, sr)
        duration = signal.size / sr
        signal = resample(signal, sr, self.sample_rate)
        wav = torch.tensor(signal, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.inference_mode():
            log_probs, lengths = self.model(wav, torch.tensor([wav.shape[1]], device=self.device))
        text = greedy_decode(log_probs.cpu(), lengths.cpu())[0]
        return STTResult(text=text, audio_duration_s=duration, model_name=self.name)
