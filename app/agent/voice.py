"""Voix : modèles gardés ou alternés selon la RAM, contrôle du son reçu, synthèse phrase par phrase."""

from __future__ import annotations

import dataclasses
import re
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Iterator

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


class NameHints:
    """Indique au modèle ce que l'assistante vient de demander : jamais la réponse attendue.

    stt-scratch : décodage guidé par la forme de la réponse (numéro, code postal, nom). Whisper : les prénoms et les noms
    connus de la boutique lui sont donnés en contexte, seulement quand le nom vient d'être demandé. Prénoms et noms sont en deux listes séparées : rien n'indique quel
    prénom va avec quel nom. La politique vérifie ensuite l'identité complète exactement comme avant.
    """

    def __init__(self, customers) -> None:
        self._names = [c["first_name"] for c in customers], [c["last_name"] for c in customers]
        self._last = {fold(c["last_name"]) for c in customers}
        self._text = (f"Prénoms : {', '.join(sorted({c["first_name"] for c in customers}))}. "
                      f"Noms : {', '.join(sorted({c["last_name"] for c in customers}))}. Numéro de commande, code postal.")

    def transcribe(self, stt: Any, signal: np.ndarray, sr: int, expected: Iterable[str] = ("nom",)) -> Any:
        if hasattr(stt, "transcribe_expecting"):
            return stt.transcribe_expecting(signal, sr, expected, self._names)
        if "nom" not in expected:
            return stt.transcribe(signal, sr)
        model = getattr(stt, "model", None)
        if not hasattr(model, "generate") or not hasattr(getattr(stt, "processor", None), "get_prompt_ids"):
            return stt.transcribe(signal, sr)                     # modèle sans contexte possible
        plain = model.generate
        prompt = stt.processor.get_prompt_ids(self._text, return_tensors="pt")
        model.generate = lambda *args, **kw: plain(*args, prompt_ids=prompt, **kw)
        try:
            result = stt.transcribe(signal, sr)
        finally:
            del model.generate                                    # rend la méthode d'origine de la classe
        said = f" {fold(result.text)} "
        if sum(f" {name} " in said for name in self._last) > 1:   # liste recopiée par le modèle : ne jamais la montrer
            return stt.transcribe(signal, sr)
        return result


# ---------------------------------------------------------------------- voix de l'assistante
@dataclass
class Clip:
    text: str
    audio: np.ndarray        # int16, mono
    sr: int


#: nombres généraux, identiques pour tous les clients : ces phrases peuvent être réutilisées
_PUBLIC_NUMBERS = re.compile(r"24 heures sur 24|7 jours sur 7|9 heures(?: à 19 heures)?")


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
            stats: dict[str, Any], stop: Callable[[], bool] | None = None) -> Iterator[Clip]:
        """Envoie chaque phrase dès qu'elle est prête. Lève l'erreur du modèle : le texte, lui, est déjà affiché.
        `stop` : la personne a interrompu ; aucune phrase suivante n'est calculée."""
        t0, stats["sentences"], stats["reused"], stats["audio_s"] = time.perf_counter(), 0, 0, 0.0
        for sentence in sentences(text):
            if stop is not None and stop():
                return
            clip = self._clips.get((model, sentence))
            if clip is not None:
                self._clips.move_to_end((model, sentence))
                stats["reused"] += 1
            else:
                tts, warning = self.service.get_model("tts", model)
                if warning and warning not in warnings:
                    warnings.append(warning)
                audio, sr = tts.synthesize(speakable(sentence, getattr(tts, "reads_punctuation", False)))
                clip = Clip(sentence, (np.clip(audio, -1, 1) * 32767).astype(np.int16), sr)
                if not re.search(r"\d", _PUBLIC_NUMBERS.sub("", sentence)) and not private & set(fold(sentence).split()):
                    self._clips[(model, sentence)] = clip
                    while len(self._clips) > self.MAX_CLIPS:
                        self._clips.popitem(last=False)
            stats["sentences"] += 1
            stats["audio_s"] += clip.audio.size / clip.sr
            stats.setdefault("first_audio_s", time.perf_counter() - t0)
            yield clip
