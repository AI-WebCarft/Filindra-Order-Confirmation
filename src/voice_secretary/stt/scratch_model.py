"""STT entraîné de zéro (§2.6) : log-Mel → CNN (sous-échantillonnage ×4) → BiLSTM → CTC sur caractères.

Taille visée ≈ 10 à 20 M paramètres. Les caractéristiques sont calculées en PyTorch (sur GPU à
l'entraînement sur Colab, sur CPU en démonstration). Poids initialisés aléatoirement.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from voice_secretary.evaluation.stt_metrics import normalize_for_wer

BLANK = "<blank>"
# Alphabet de sortie : lettres françaises, espace, apostrophe. Les nombres sont écrits en lettres
# (normalize_for_wer), comme le préconise le §5.2 : le modèle ne produit jamais de chiffres.
ALPHABET = list(" '" + "abcdefghijklmnopqrstuvwxyz" + "àâäæçéèêëîïôöœùûüÿ")


@dataclass
class STTConfig:
    sample_rate: int = 16000
    n_mels: int = 80
    n_fft: int = 400          # 25 ms
    hop: int = 160            # 10 ms
    conv_channels: int = 32
    hidden: int = 320
    layers: int = 3
    dropout: float = 0.2


def text_to_targets(text: str) -> list[int]:
    t = normalize_for_wer(text).replace("' ", "'")
    index = {c: i + 1 for i, c in enumerate(ALPHABET)}        # 0 = blank
    return [index[c] for c in t if c in index]


def targets_to_text(ids: list[int]) -> str:
    return "".join(ALPHABET[i - 1] for i in ids if 0 < i <= len(ALPHABET))


class LogMel(nn.Module):
    def __init__(self, cfg: STTConfig) -> None:
        super().__init__()
        import librosa

        fb = librosa.filters.mel(sr=cfg.sample_rate, n_fft=cfg.n_fft, n_mels=cfg.n_mels, fmin=20, fmax=7600)
        self.register_buffer("fb", torch.tensor(fb, dtype=torch.float32))
        self.register_buffer("window", torch.hann_window(cfg.n_fft))
        self.n_fft, self.hop = cfg.n_fft, cfg.hop

    def forward(self, wav: torch.Tensor) -> torch.Tensor:     # (B, N) → (B, T, n_mels)
        spec = torch.stft(wav, self.n_fft, self.hop, window=self.window, return_complex=True).abs().pow(2)
        mel = torch.matmul(self.fb, spec).clamp_min(1e-10).log()
        mel = (mel - mel.mean(dim=(1, 2), keepdim=True)) / (mel.std(dim=(1, 2), keepdim=True) + 1e-5)
        return mel.transpose(1, 2)


def spec_augment(x: torch.Tensor, freq_masks: int = 2, time_masks: int = 2, F: int = 15, max_T: float = 0.08):
    """SpecAugment (masquage de fréquences et de temps), à l'entraînement uniquement."""
    b, t, f = x.shape
    x = x.clone()
    for i in range(b):
        for _ in range(freq_masks):
            w = np.random.randint(0, F + 1)
            s = np.random.randint(0, max(1, f - w))
            x[i, :, s:s + w] = 0
        for _ in range(time_masks):
            w = np.random.randint(0, max(1, int(t * max_T)) + 1)
            s = np.random.randint(0, max(1, t - w))
            x[i, s:s + w, :] = 0
    return x


class CTCModel(nn.Module):
    def __init__(self, cfg: STTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.features = LogMel(cfg)
        c = cfg.conv_channels
        self.conv = nn.Sequential(
            nn.Conv2d(1, c, 3, stride=2, padding=1), nn.BatchNorm2d(c), nn.GELU(),
            nn.Conv2d(c, c, 3, stride=2, padding=1), nn.BatchNorm2d(c), nn.GELU(),
        )
        conv_out = c * math.ceil(math.ceil(cfg.n_mels / 2) / 2)
        self.lstm = nn.LSTM(conv_out, cfg.hidden, num_layers=cfg.layers, bidirectional=True,
                            batch_first=True, dropout=cfg.dropout)
        self.drop = nn.Dropout(cfg.dropout)
        self.out = nn.Linear(2 * cfg.hidden, len(ALPHABET) + 1)

    @staticmethod
    def output_lengths(frames: torch.Tensor) -> torch.Tensor:
        return ((frames - 1) // 2 + 1 - 1) // 2 + 1

    def forward(self, wav: torch.Tensor, wav_lengths: torch.Tensor, augment: bool = False):
        """(B, N) audio 16 kHz → log-probabilités (T', B, V) pour la CTC, et longueurs T'."""
        x = self.features(wav)
        frames = wav_lengths // self.cfg.hop + 1
        if augment:
            x = spec_augment(x)
        x = self.conv(x.unsqueeze(1))                         # (B, C, T/4, F/4)
        b, c, t, f = x.shape
        x = x.permute(0, 2, 1, 3).reshape(b, t, c * f)
        x, _ = self.lstm(x)
        logits = self.out(self.drop(x))
        lengths = self.output_lengths(frames).clamp(max=t)
        return logits.log_softmax(-1).transpose(0, 1), lengths


def greedy_decode(log_probs: torch.Tensor, lengths: torch.Tensor) -> list[str]:
    """Décodage glouton CTC : meilleur symbole par trame, répétitions fusionnées, blancs retirés."""
    best = log_probs.argmax(-1).transpose(0, 1)               # (B, T)
    texts = []
    for seq, n in zip(best.tolist(), lengths.tolist()):
        out, prev = [], 0
        for s in seq[:n]:
            if s != prev and s != 0:
                out.append(s)
            prev = s
        texts.append(" ".join(targets_to_text(out).split()))
    return texts


def save_checkpoint(path: Path, model: CTCModel, meta: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "model.pt")
    (path / "config.json").write_text(json.dumps({"config": asdict(model.cfg), "alphabet": ALPHABET, **meta},
                                                 ensure_ascii=False, indent=1), encoding="utf-8")


def load_checkpoint(path: Path) -> tuple[CTCModel, dict]:
    meta = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if meta["alphabet"] != ALPHABET:
        raise ValueError("Checkpoint incompatible : alphabet différent.")
    model = CTCModel(STTConfig(**meta["config"]))
    model.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
    return model.eval(), meta
