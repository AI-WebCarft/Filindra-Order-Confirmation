"""Voix : modèles gardés ou alternés selon la RAM, contrôle du son reçu, synthèse phrase par phrase."""

from __future__ import annotations

import dataclasses
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

from agent.speech import sentences, speakable
from voice_secretary.service import VoiceSecretaryService
from voice_secretary.text.normalize import fold


class VoiceService(VoiceSecretaryService):
    """Service existant ; Whisper et MMS restent ensemble en mémoire SEULEMENT si la marge du garde-fou est respectée.

    Le contrôle de la RAM est celui du service, inchangé (même calcul, même marge). Si la RAM libre, mesurée avec le
    premier modèle déjà chargé, ne suffit pas pour le second, le premier est déchargé : ils alternent.
    """

    def _load(self, kind: str, name: str) -> Any:
        base, key = self.settings, (kind, name)
        heavy = [k for k in self._models if self._is_heavy(k)]
        if (key not in self._models and self._is_heavy(key) and len(heavy) == 1 and {kind, heavy[0][0]} == {"stt", "tts"}
                and self._available() >= self.ram_gb(kind, name) + base.ram_margin_gb):
            self.settings = dataclasses.replace(base, max_heavy_models=2)
        try:
            return super()._load(kind, name)
        finally:
            self.settings = base


# ---------------------------------------------------------------------- son reçu
MIN_SECONDS = 0.25
SILENCE_RMS = 0.003          # environ -50 dB : en dessous, aucune voix exploitable (à régler avec le vrai micro, étape 5)
MAX_CHARS_PER_SECOND = 35    # personne ne parle plus vite : texte inventé par le modèle

# Textes que Whisper produit sur du bruit ou du silence, jamais dits par un client.
_INVENTED = re.compile(r"sous titr|amara org|radio canada|regarde cette video|abonnez vous|prochaine video|merci d avoir regarde")


def audio_problem(signal: np.ndarray, sr: int) -> str | None:
    if signal.size < MIN_SECONDS * sr:
        return "trop_court"
    frame = max(1, int(0.03 * sr))
    n = signal.size // frame
    rms = np.sqrt(np.mean(signal[: n * frame].reshape(n, frame) ** 2, axis=1))
    return "silence" if float(rms.max()) < SILENCE_RMS else None


def transcript_problem(text: str, seconds: float) -> str | None:
    """Transcription à ne pas transmettre au NLU : vide, bruit, texte inventé ou répété en boucle."""
    words = fold(re.sub(r"\[[^\]]*\]|\([^)]*\)|♪", " ", text)).split()
    if not any(any(c.isalnum() for c in w) for w in words):
        return "vide"
    if _INVENTED.search(" ".join(words)):
        return "texte_invente"
    if len(words) >= 8 and len(set(words)) / len(words) < 0.3:
        return "repetition"
    if len(text) > 20 + MAX_CHARS_PER_SECOND * seconds:
        return "trop_long"
    return None


# ---------------------------------------------------------------------- voix de l'assistante
@dataclass
class Clip:
    text: str
    audio: np.ndarray        # int16, mono
    sr: int


class Speaker:
    """Synthèse phrase par phrase. Une phrase générale déjà dite (accueil, relance) n'est pas recalculée.

    Les phrases qui contiennent un chiffre ou le nom du client ne sont jamais gardées ; rien n'est écrit sur le disque.
    """

    MAX_CLIPS = 48

    def __init__(self, service: VoiceSecretaryService) -> None:
        self.service = service
        self._clips: OrderedDict[tuple[str, str], Clip] = OrderedDict()

    def knows(self, text: str, model: str) -> bool:
        return all((model, s) in self._clips for s in sentences(text))

    def say(self, text: str, model: str, private: frozenset[str], warnings: list[str],
            stats: dict[str, Any]) -> Iterator[Clip]:
        """Envoie chaque phrase dès qu'elle est prête. Lève l'erreur du modèle : le texte, lui, est déjà affiché."""
        t0, stats["sentences"], stats["reused"], stats["audio_s"] = time.perf_counter(), 0, 0, 0.0
        for sentence in sentences(text):
            clip = self._clips.get((model, sentence))
            if clip is not None:
                self._clips.move_to_end((model, sentence))
                stats["reused"] += 1
            else:
                tts, warning = self.service.get_model("tts", model)
                if warning and warning not in warnings:
                    warnings.append(warning)
                audio, sr = tts.synthesize(speakable(sentence))
                clip = Clip(sentence, (np.clip(audio, -1, 1) * 32767).astype(np.int16), sr)
                if not re.search(r"\d", sentence) and not private & set(fold(sentence).split()):
                    self._clips[(model, sentence)] = clip
                    while len(self._clips) > self.MAX_CLIPS:
                        self._clips.popitem(last=False)
            stats["sentences"] += 1
            stats["audio_s"] += clip.audio.size / clip.sr
            stats.setdefault("first_audio_s", time.perf_counter() - t0)
            yield clip
