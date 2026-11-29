"""STT pré-entraîné : openai/whisper-base (référence) ou whisper-small (option) – §2.6.

Langue forcée au français, tâche « transcribe », décodage glouton (reproductible).
"""

from __future__ import annotations

import numpy as np

from voice_secretary.audio import resample
from voice_secretary.stt.base import STTModel, STTResult

HF_IDS = {"whisper-base": "openai/whisper-base", "whisper-small": "openai/whisper-small"}


class WhisperSTT(STTModel):
    name = "whisper-base"
    sample_rate = 16000

    def __init__(self, model_name: str | None = None, hf_id: str | None = None, device: str = "cpu") -> None:
        super().__init__(model_name)
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self._torch = torch
        self.hf_id = hf_id or HF_IDS.get(self.name, HF_IDS["whisper-base"])
        self.device = device
        self.processor = WhisperProcessor.from_pretrained(self.hf_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(self.hf_id).to(device).eval()

    def transcribe(self, audio: np.ndarray, sr: int) -> STTResult:
        signal = self.validate_audio(audio, sr)
        duration = signal.size / sr
        signal = resample(signal, sr, self.sample_rate)
        features = self.processor(signal, sampling_rate=self.sample_rate, return_tensors="pt").input_features
        with self._torch.inference_mode():
            # décodage glouton par défaut (generation_config du modèle) ; langue et tâche forcées
            ids = self.model.generate(features.to(self.device), language="fr", task="transcribe")
        text = self.processor.batch_decode(ids, skip_special_tokens=True,
                                           clean_up_tokenization_spaces=False)[0].strip()
        return STTResult(text=text, audio_duration_s=duration, model_name=self.name)
