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
from voice_secretary.stt.scratch_stt import ScratchSTT

CORPUS = PROJECT_ROOT / "data" / "nlu" / "train.jsonl"
IDENTITY = ("numero_commande", "nom", "code_postal")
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


def split_at_pauses(x: np.ndarray, sr: int, pause: float = 0.6, shortest: float = 0.8) -> list[np.ndarray]:
    """Une longue réponse (« je m'appelle… » pause « mon numéro est… ») en morceaux, chacun proche d'une phrase
    d'entraînement. Les morceaux très courts (chiffres dictés un par un) restent ensemble."""
    hop = sr // 50
    n = x.size // hop
    if n < 50:
        return [x]
    level = 10 * np.log10((x[:n * hop].reshape(n, hop) ** 2).mean(1) + 1e-10)
    level = np.convolve(np.pad(level, 2, "edge"), np.ones(5) / 5, "valid")
    low, high = np.percentile(level, 10), np.percentile(level, 95)
    if high - low < 9:                                         # pas de pause nette : bruit continu ou parole continue
        return [x]
    voiced = np.flatnonzero(level > low + .35 * (high - low))
    cuts = np.flatnonzero(np.diff(voiced) > pause * 50)
    spans = list(zip(voiced[np.r_[0, cuts + 1]].tolist(), voiced[np.r_[cuts, voiced.size - 1]].tolist()))
    short = lambda span: span[1] - span[0] < shortest * 50  # noqa: E731
    merged, dictated = [spans[0]], short(spans[0])
    for span in spans[1:]:
        if dictated and short(span):
            merged[-1] = (merged[-1][0], span[1])
        else:
            merged.append(span)
            dictated = short(span)
    edge = sr // 4
    return [x[max(0, a * hop - edge):min(x.size, (b + 1) * hop + edge)] for a, b in merged]


# Poids utilisés par l'application : deuxième entraînement (notebook 04b). Le premier reste dans models/stt_scratch :
# remettre ce nom de dossier ici suffit pour y revenir.
APP_CHECKPOINT = PROJECT_ROOT / "models" / "stt_scratch_v2"


class GuidedScratchSTT(ScratchSTT):
    @staticmethod
    def is_ready(checkpoint: str | Path = APP_CHECKPOINT) -> bool:
        return ScratchSTT.is_ready(checkpoint)

    def __init__(self, model_name: str | None = None, checkpoint: str | Path = APP_CHECKPOINT, device: str = "cpu",
                 corpus: Path = CORPUS) -> None:
        super().__init__(model_name, checkpoint, device)
        self.decoder = Decoder(corpus)
        self.last_reading: Reading | None = None

    def log_probs(self, audio: np.ndarray, sr: int) -> np.ndarray:
        return self._log_probs(self._clean(audio, sr))

    def _clean(self, audio: np.ndarray, sr: int) -> np.ndarray:
        return reduce_noise(resample(self.validate_audio(audio, sr), sr, self.sample_rate).astype(np.float32))

    def _log_probs(self, signal: np.ndarray) -> np.ndarray:
        wav = torch.from_numpy(add_margins(signal, self.sample_rate)).to(self.device).unsqueeze(0)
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
        expected, signal = tuple(expected), self._clean(audio, sr)
        # Seulement pour les trois informations d'identité : ailleurs, perdre un morceau (« ne… pas ») changerait le sens.
        parts = split_at_pauses(signal, self.sample_rate) if set(expected) & set(IDENTITY) else [signal]
        readings = [self.decoder.read(self._log_probs(p), expected) for p in parts]
        kept = [r for r in readings if not r.rejected]
        self.last_reading = readings[0] if len(readings) == 1 else Reading(
            ". ".join(r.text for r in kept), min((r.confidence for r in kept), default=0.0),
            any(r.guided for r in kept), not kept)
        return STTResult(self.last_reading.text, np.asarray(audio).shape[0] / sr, self.name)
