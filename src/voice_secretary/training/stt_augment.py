"""Variations des conditions d'enregistrement pour l'entraînement du STT scratch (sur le signal, avant le log-Mel).

Diagnostic du 21/12/2026 : le modèle n'a vu que des livres audio propres (CER 0,27 en validation, 0,485 sur un micro
de PC portable). On apprend donc aussi des versions modifiées de chaque phrase :
- vitesse 0,9 / 1,0 / 1,1 (débit et hauteur de voix) ;
- gain de -12 à +6 dB, avec un léger écrêtage parfois (micro saturé) ;
- bruit de fond coloré (blanc, rose, brun, ronflement 50 Hz) à un rapport signal/bruit de 5 à 30 dB ;
- réverbération d'une pièce (réponse impulsionnelle synthétique, RT60 de 0,15 à 0,6 s) ;
- bande passante d'un micro ou d'un téléphone (passe-haut 80–300 Hz, passe-bas 3,4–7,5 kHz) ;
- silence ou bruit faible de 0 à 0,6 s avant et après la parole, comme les découpes du VAD de l'application.

Tout dépend d'un générateur fourni : le même (graine, pas, rang) redonne exactement le même signal, ce qui garde la
reprise exacte après coupure. Les phrases de validation et de test ne passent JAMAIS par ici.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SR = 16000


@dataclass(frozen=True)
class WaveAugment:
    speeds: tuple[float, ...] = (0.9, 1.0, 1.1)
    gain_db: tuple[float, float] = (-12.0, 6.0)
    p_clip: float = 0.05
    p_noise: float = 0.6
    snr_db: tuple[float, float] = (5.0, 30.0)
    p_reverb: float = 0.3
    rt60_s: tuple[float, float] = (0.15, 0.6)
    p_band: float = 0.3
    p_pad: float = 0.8
    pad_s: float = 0.6


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64))) if x.size else 0.0


def change_speed(x: np.ndarray, factor: float) -> np.ndarray:
    """Comme une bande lue plus vite ou plus lentement : durée ÷ factor, hauteur × factor."""
    if factor == 1.0 or x.size < 2:
        return x
    n = max(2, int(round(x.size / factor)))
    return np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x).astype(np.float32)


def colored_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    kind = rng.integers(4)
    if kind == 3:                                                   # ronflement secteur et harmoniques
        t = np.arange(n) / SR
        f0 = rng.choice([50.0, 60.0])
        return sum(np.sin(2 * np.pi * f0 * k * t + rng.uniform(0, 6.3)) / k for k in (1, 2, 3)).astype(np.float32) \
            + 0.1 * rng.standard_normal(n).astype(np.float32)
    if kind == 0:
        return rng.standard_normal(n, dtype=np.float32)
    from scipy import fft

    m = fft.next_fast_len(n, real=True)                             # FFT rapide puis découpe (audit du 21/12 : 40 ms
    spec = fft.rfft(rng.standard_normal(m, dtype=np.float32))       # par clip sur une longueur quelconque)
    f = np.maximum(np.fft.rfftfreq(m, 1 / SR), 20.0).astype(np.float32)
    spec /= np.sqrt(f) if kind == 1 else f                          # rose : 1/f en puissance ; brun : 1/f²
    return fft.irfft(spec, m)[:n].astype(np.float32)


def add_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    noise = colored_noise(x.size, rng)
    s, b = _rms(x), _rms(noise)
    if s == 0 or b == 0:
        return x
    return (x + noise * (s / b) / 10 ** (snr_db / 20)).astype(np.float32)


def reverberate(x: np.ndarray, rt60: float, rng: np.random.Generator) -> np.ndarray:
    """Réponse impulsionnelle : son direct puis bruit à décroissance exponentielle (-60 dB à rt60)."""
    from scipy.signal import fftconvolve

    n = int(rt60 * SR)
    t = np.arange(n) / SR
    rir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    rir[0] = 1.0 / rng.uniform(0.2, 0.6)                            # rapport direct / réverbéré variable
    rir /= np.sqrt(np.sum(rir ** 2))
    y = fftconvolve(x, rir)[: x.size]
    return (y * (_rms(x) / max(_rms(y), 1e-9))).astype(np.float32)


def band_limit(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    from scipy.signal import butter, sosfilt

    low, high = rng.uniform(80, 300), rng.uniform(3400, 7500)
    sos = butter(4, [low, high], btype="bandpass", fs=SR, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def augment_wave(x: np.ndarray, rng: np.random.Generator, cfg: WaveAugment = WaveAugment()) -> np.ndarray:
    """Une variante de `x` (16 kHz, float32). Ne modifie jamais `x` ; la sortie reste finie et dans [-1, 1]."""
    y = change_speed(np.asarray(x, dtype=np.float32), float(rng.choice(cfg.speeds)))
    if rng.random() < cfg.p_reverb:
        y = reverberate(y, rng.uniform(*cfg.rt60_s), rng)
    if rng.random() < cfg.p_band:
        y = band_limit(y, rng)
    if rng.random() < cfg.p_pad:                                    # avant le bruit : il couvre aussi les marges
        before, after = (int(rng.uniform(0, cfg.pad_s) * SR) for _ in range(2))
        y = np.concatenate([np.zeros(before, np.float32), y, np.zeros(after, np.float32)])
    if rng.random() < cfg.p_noise:
        y = add_noise(y, rng.uniform(*cfg.snr_db), rng)
    elif y.size:
        y = y + (1e-4 * rng.standard_normal(y.size)).astype(np.float32)   # jamais de silence numérique parfait
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if peak > 0:
        y = y / peak * min(1.0, 0.5 * 10 ** (rng.uniform(*cfg.gain_db) / 20))
    if rng.random() < cfg.p_clip:
        y = y * rng.uniform(1.5, 3.0)
    y = np.clip(np.nan_to_num(y), -1.0, 1.0).astype(np.float32)
    return y
