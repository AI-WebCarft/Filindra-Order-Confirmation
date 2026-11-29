"""Utilitaires audio communs : conversion mono float32, rééchantillonnage, lecture/écriture."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def to_mono_float32(audio: np.ndarray) -> np.ndarray:
    """Accepte int16/int32/float, mono ou stéréo ((n, c) ou (c, n)) → float32 mono dans [-1, 1]."""
    signal = np.asarray(audio)
    if np.issubdtype(signal.dtype, np.integer):
        signal = signal.astype(np.float32) / float(np.iinfo(signal.dtype).max)
    else:
        signal = signal.astype(np.float32)
    if signal.ndim == 2:
        channel_axis = 1 if signal.shape[1] < signal.shape[0] else 0
        signal = signal.mean(axis=channel_axis)
    if signal.ndim != 1:
        raise ValueError(f"Signal audio de dimension inattendue : {signal.shape}")
    return np.clip(signal, -1.0, 1.0)


def resample(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return audio.astype(np.float32, copy=False)
    import librosa

    return librosa.resample(audio.astype(np.float32), orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)


def load_audio(path: str | Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    import soundfile as sf

    data, sr = sf.read(str(path), always_2d=False)
    signal = to_mono_float32(data)
    if target_sr is not None and sr != target_sr:
        signal, sr = resample(signal, sr, target_sr), target_sr
    return signal, sr


def save_audio(path: str | Path, audio: np.ndarray, sr: int) -> None:
    import soundfile as sf

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), to_mono_float32(audio), sr, subtype="PCM_16")
