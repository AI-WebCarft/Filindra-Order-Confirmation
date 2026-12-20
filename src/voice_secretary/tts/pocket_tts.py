"""TTS pré-entraîné : Pocket TTS (Kyutai), modèle français, voix « Estelle », rendu « Proche et nette ».

Licences : code MIT ; modèle français et voix Estelle CC BY 4.0 (attribution : Kyutai, https://huggingface.co/kyutai).
La licence interdit de se faire passer pour une personne réelle : l'agente se présente toujours comme un programme.

Choisie à l'écoute le 20/12/2026 (six rendus comparés). Le rendu « Proche et nette » a été mesuré à part :
filtre passe-haut 80 Hz, -2,5 dB à 280 Hz (moins de « boîte »), +8 dB au-dessus de 1,6 kHz (présence), compression
douce 1,8:1, un seul gain fixe pour toute la voix (≈ -16 LUFS), limiteur à -1,5 dBFS. Environ 20 ms de calcul par
seconde de voix. Aucun fichier n'est écrit : le son reste en mémoire.
"""

from __future__ import annotations

import numpy as np

from voice_secretary.tts.base import TTSModel

VOICE = "estelle"
LANGUAGE = "french"            # modèle de 100 M paramètres ; « french_24l » est plus lourd (≈ 750 Mo)
GAIN_DB = 8.4                  # gain fixe mesuré sur les essais Estelle pour atteindre ≈ -16 LUFS après le rendu
CEILING_DB = -1.5


def _biquad(kind: str, f0: float, gain_db: float, q: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Filtres de l'« Audio EQ Cookbook » (R. Bristow-Johnson) : correcteur en cloche ou en plateau aigu."""
    a_ = 10 ** (gain_db / 40)
    w = 2 * np.pi * f0 / sr
    alpha, cos = np.sin(w) / (2 * q), np.cos(w)
    if kind == "peak":
        b = [1 + alpha * a_, -2 * cos, 1 - alpha * a_]
        a = [1 + alpha / a_, -2 * cos, 1 - alpha / a_]
    else:                                                     # plateau aigu
        r = 2 * np.sqrt(a_) * alpha
        b = [a_ * ((a_ + 1) + (a_ - 1) * cos + r), -2 * a_ * ((a_ - 1) + (a_ + 1) * cos), a_ * ((a_ + 1) + (a_ - 1) * cos - r)]
        a = [(a_ + 1) - (a_ - 1) * cos + r, 2 * ((a_ - 1) - (a_ + 1) * cos), (a_ + 1) - (a_ - 1) * cos - r]
    return np.array(b) / a[0], np.array(a) / a[0]


def close_and_clear(x: np.ndarray, sr: int) -> np.ndarray:
    """Rendu « Proche et nette » ; mêmes réglages que l'essai validé à l'écoute."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    from scipy.signal import butter, lfilter, sosfilt

    x = sosfilt(butter(2, 80, "high", fs=sr, output="sos"), x)
    x = lfilter(*_biquad("peak", 280, -2.5, 0.8, sr), x)
    x = lfilter(*_biquad("shelf", 1600, 8.0, 0.7, sr), x)
    # compression douce : -24 dB, 1,8:1 ; attaque 20 ms, relâchement 60 ms
    k = np.exp(-1 / (0.02 * sr))
    level = 20 * np.log10(np.sqrt(lfilter([1 - k], [1, -k], x ** 2) + 1e-12))
    gain = np.minimum(0, (-24 - level) * (1 - 1 / 1.8))
    k = np.exp(-1 / (0.06 * sr))
    x = x * 10 ** (lfilter([1 - k], [1, -k], gain) / 20)
    x = x * 10 ** (GAIN_DB / 20)
    # limiteur : la crête ne dépasse jamais -1,5 dBFS
    n = int(0.005 * sr) | 1
    g = np.minimum(1, 10 ** (CEILING_DB / 20) / (np.abs(x) + 1e-9))
    g = uniform_filter1d(minimum_filter1d(g, 2 * n + 1), n)
    return np.clip(x * g, -1, 1).astype(np.float32)


class PocketTTS(TTSModel):
    name = "pocket-tts-estelle"
    #: lit la ponctuation et les majuscules (intonation, pauses) ; les chiffres doivent rester écrits en lettres
    reads_punctuation = True

    def __init__(self, model_name: str | None = None, voice: str = VOICE, language: str = LANGUAGE, seed: int = 42) -> None:
        super().__init__(model_name)
        import torch
        from pocket_tts import TTSModel as Pocket

        self._torch = torch
        self.seed = seed
        self.model = Pocket.load_model(language=language)    # hors ligne : fichiers déjà dans le cache local
        self.sample_rate = int(self.model.sample_rate)
        self.voice = self.model.get_state_for_audio_prompt(voice)

    def synthesize(self, text: str) -> tuple[np.ndarray, int]:
        text = self.validate_text(text)
        self._torch.manual_seed(self.seed)                   # même phrase, même voix : reproductible
        # pas d'inference_mode : la bibliothèque met à jour en place l'état de la voix (elle gère elle-même les gradients)
        parts = [c.flatten() for c in self.model.generate_audio_stream(self.voice, text)]
        if not parts:
            raise ValueError("Aucun son produit.")
        audio = self._torch.cat(parts).float().numpy()
        return close_and_clear(audio, self.sample_rate), self.sample_rate
