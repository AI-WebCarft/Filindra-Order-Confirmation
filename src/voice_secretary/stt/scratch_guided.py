"""STT « from scratch » tel que l'application l'utilise : poids d'origine inchangés, son préparé et décodage amélioré.

`scratch_stt.ScratchSTT` reste la version de départ (décodage glouton) : les deux se comparent sur les mêmes sons avec
evaluation/eval_stt_synthetique.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from voice_secretary.audio import resample
from voice_secretary.config import PROJECT_ROOT
from voice_secretary.stt.base import STTResult
from voice_secretary.stt.scratch_decoder import Decoder, Reading
from voice_secretary.stt.scratch_stt import DEFAULT_CHECKPOINT, ScratchSTT

CORPUS = PROJECT_ROOT / "data" / "nlu" / "train.jsonl"
MARGIN_SECONDS = 0.4             # le réseau a appris sur des phrases entourées de calme : sans marge il perd les bords


def reduce_noise(x: np.ndarray, strength: float = 1.2, floor: float = 0.3) -> np.ndarray:
    """Soustraction spectrale douce : le bruit constant est estimé sur les instants les plus calmes du message."""
    if x.size < 2048:
        return x
    window = torch.hann_window(512)
    spec = torch.stft(torch.from_numpy(x), 512, 128, window=window, return_complex=True)
    power = spec.abs().numpy() ** 2
    energy = power.mean(0)
    noise = power[:, energy <= np.percentile(energy, 15)].mean(1, keepdims=True)
    gain = np.maximum(1 - strength * noise / (power + 1e-12), 0)
    padded = np.pad(gain, ((0, 0), (1, 1)))
    gain = np.maximum(np.sqrt((padded[:, :-2] + padded[:, 1:-1] + padded[:, 2:]) / 3), floor)
    return torch.istft(spec * torch.from_numpy(gain.astype(np.float32)), 512, 128, window=window, length=x.size).numpy()


def add_margins(x: np.ndarray, sr: int, seconds: float = MARGIN_SECONDS) -> np.ndarray:
    """Calme avant et après la phrase, au niveau du fond sonore réel (un silence parfait n'existe pas à l'entraînement)."""
    n, frames = int(seconds * sr), x[:x.size // 320 * 320].reshape(-1, 320)
    level = float(np.percentile(np.sqrt((frames ** 2).mean(1) + 1e-12), 5)) if len(frames) else 1e-6
    calm = np.random.default_rng(0).standard_normal(2 * n).astype(np.float32) * level
    return np.concatenate([calm[:n], x, calm[n:]]).astype(np.float32)


class GuidedScratchSTT(ScratchSTT):
    def __init__(self, model_name: str | None = None, checkpoint: str | Path = DEFAULT_CHECKPOINT, device: str = "cpu",
                 corpus: Path = CORPUS) -> None:
        super().__init__(model_name, checkpoint, device)
        self.decoder = Decoder(corpus)
        self.last_reading: Reading | None = None

    def log_probs(self, audio: np.ndarray, sr: int) -> np.ndarray:
        signal = resample(self.validate_audio(audio, sr), sr, self.sample_rate).astype(np.float32)
        wav = torch.from_numpy(add_margins(reduce_noise(signal), self.sample_rate)).to(self.device).unsqueeze(0)
        with torch.inference_mode():
            lp, lengths = self.model(wav, torch.tensor([wav.shape[1]], device=self.device))
        return lp[:int(lengths[0]), 0].cpu().numpy()

    def transcribe(self, audio: np.ndarray, sr: int) -> STTResult:
        return self.transcribe_expecting(audio, sr, ())

    def transcribe_expecting(self, audio: np.ndarray, sr: int, expected: Iterable[str],
                             names: tuple[Iterable[str], Iterable[str]] = ((), ())) -> STTResult:
        """`expected` : informations demandées au client (numero_commande, nom, code_postal), jamais leur valeur.
        `names` : TOUS les prénoms et TOUS les noms de la boutique. Texte vide : lecture refusée, trop incertaine."""
        self.decoder.use_names(*names)
        self.last_reading = self.decoder.read(self.log_probs(audio, sr), expected)
        return STTResult(self.last_reading.text, np.asarray(audio).shape[0] / sr, self.name)
