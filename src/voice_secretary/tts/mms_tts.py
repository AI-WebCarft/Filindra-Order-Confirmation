"""TTS pré-entraîné : facebook/mms-tts-fra (VITS, licence CC-BY-NC 4.0, usage non commercial) – §2.6.

VITS est stochastique : la graine est fixée à chaque synthèse pour un résultat reproductible.
"""

from __future__ import annotations

import re

import numpy as np

from voice_secretary.tts.base import TTSModel

HF_ID = "facebook/mms-tts-fra"
MAX_CHARS_PER_CHUNK = 220


def split_sentences(text: str, max_chars: int = MAX_CHARS_PER_CHUNK) -> list[str]:
    """Découpe en phrases (puis en morceaux) pour éviter les synthèses trop longues d'un bloc."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?…])\s+", text) if s.strip()]
    chunks: list[str] = []
    for s in sentences:
        while len(s) > max_chars:
            cut = s.rfind(",", 0, max_chars)
            cut = cut if cut > 0 else s.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            chunks.append(s[:cut + 1].strip())
            s = s[cut + 1:].strip()
        if s:
            chunks.append(s)
    return chunks


def prepare_text(text: str) -> str:
    """Adapte quelques symboles pour une lecture correcte (le modèle lit mal « € » ou « × »)."""
    text = re.sub(r"(\d+),(\d{2}) €", r"\1 euros \2", text)
    text = text.replace("€", " euros").replace("×", "fois").replace("«", "").replace("»", "")
    text = re.sub(r"(\d+) h (\d+)", r"\1 heures \2", text)
    text = re.sub(r"(\d+) h\b", r"\1 heures", text)
    return re.sub(r"\s+", " ", text).strip()


class MMSTTS(TTSModel):
    name = "mms-tts-fra"

    def __init__(self, model_name: str | None = None, hf_id: str = HF_ID, device: str = "cpu",
                 seed: int = 42, pause_s: float = 0.25) -> None:
        super().__init__(model_name)
        import torch
        from transformers import AutoTokenizer, VitsModel

        self._torch = torch
        self.device = device
        self.seed = seed
        self.pause_s = pause_s
        self.tokenizer = AutoTokenizer.from_pretrained(hf_id)
        self.model = VitsModel.from_pretrained(hf_id).to(device).eval()
        self.sample_rate = int(self.model.config.sampling_rate)

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        text = prepare_text(self.validate_text(text))
        pause = np.zeros(int(self.pause_s * self.sample_rate), dtype=np.float32)
        pieces: list[np.ndarray] = []
        for chunk in split_sentences(text):
            inputs = self.tokenizer(chunk, return_tensors="pt").to(self.device)
            if inputs["input_ids"].shape[1] == 0:
                continue
            self._torch.manual_seed(self.seed)
            with self._torch.inference_mode():
                wav = self.model(**inputs).waveform[0].cpu().numpy().astype(np.float32)
            pieces.extend([wav, pause])
        if not pieces:
            raise ValueError("Texte vide après préparation.")
        audio = np.concatenate(pieces[:-1])
        peak = float(np.max(np.abs(audio))) or 1.0
        return (audio / peak * 0.95).astype(np.float32), self.sample_rate
