"""Pipeline vocal complet : audio du client → STT → gestionnaire de dialogue → TTS (§2.1).

Les trois modèles sont interchangeables ; le gestionnaire de dialogue (Python) reste le seul
décideur. Chaque étape est chronométrée et journalisée.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from voice_secretary.audio import to_mono_float32
from voice_secretary.dialogue.manager import DialogueManager, TurnResult
from voice_secretary.dialogue.state import DialogueState
from voice_secretary.stt.base import STTModel, STTResult
from voice_secretary.text.normalize import normalize_spoken_numbers
from voice_secretary.tts.base import TTSModel


class InputTooLongError(ValueError):
    pass


@dataclass
class PipelineResult:
    stt: STTResult | None
    turn: TurnResult | None
    reply_audio: np.ndarray | None
    reply_sr: int | None
    timings: dict[str, float] = field(default_factory=dict)
    tts_error: str | None = None


class VoicePipeline:
    def __init__(self, stt: STTModel | None, manager: DialogueManager, tts: TTSModel | None,
                 max_input_seconds: float = 30.0) -> None:
        self.stt = stt
        self.manager = manager
        self.tts = tts
        self.max_input_seconds = max_input_seconds

    def _log(self, event: str, state: DialogueState, upcoming_turn: bool = False, **data) -> None:
        """`upcoming_turn` : événement du tour client qui commence (audio, STT), journalisé AVANT que
        le gestionnaire n'enregistre le message ; il doit porter le numéro de ce nouveau tour."""
        if self.manager.logger is not None:
            turn = state.turn_index + (1 if upcoming_turn else 0)
            self.manager.logger.log(event, turn=turn, **data)

    def process_audio(self, audio: np.ndarray, sr: int, state: DialogueState) -> PipelineResult:
        if self.stt is None:
            raise ValueError("Aucun modèle STT chargé.")
        signal = to_mono_float32(audio)
        duration = signal.size / sr
        if duration > self.max_input_seconds:
            raise InputTooLongError(f"Message de {duration:.0f} s : maximum {self.max_input_seconds:.0f} s.")
        self._log("user_audio", state, upcoming_turn=True, duration_s=duration, sample_rate=sr)

        t0 = time.perf_counter()
        try:
            stt_result = self.stt.transcribe(signal, sr)
        except Exception as exc:        # ex. RAM insuffisante : le refus reste visible dans le journal
            self._log("error", state, upcoming_turn=True, stage="stt", model=self.stt.name, message=str(exc))
            raise
        stt_s = time.perf_counter() - t0
        transcript = normalize_spoken_numbers(stt_result.text)
        self._log("stt_result", state, upcoming_turn=True, model=self.stt.name, text=stt_result.text,
                  normalized_text=transcript, latency_s=stt_s)

        result = self.process_text(transcript, state)
        result.stt = stt_result
        result.timings = {"stt_s": stt_s, **result.timings}
        return result

    def process_text(self, text: str, state: DialogueState) -> PipelineResult:
        """Même chemin sans audio en entrée (saisie au clavier), réponse vocale comprise."""
        turn = self.manager.handle_text(text, state)
        timings = {**turn.timings}
        audio, sr, tts_error = self.speak(turn.reply, state, timings)
        return PipelineResult(None, turn, audio, sr, timings, tts_error)

    def speak(self, text: str, state: DialogueState, timings: dict | None = None):
        """Synthèse vocale ; une erreur TTS n'interrompt jamais le dialogue (le texte reste affiché)."""
        if self.tts is None:
            return None, None, None
        t0 = time.perf_counter()
        try:
            audio, sr = self.tts.synthesize(text)
        except Exception as exc:  # démo robuste : on garde la réponse texte
            self._log("error", state, stage="tts", model=self.tts.name, message=str(exc))
            return None, None, str(exc)
        tts_s = time.perf_counter() - t0
        if timings is not None:
            timings["tts_s"] = tts_s
        self._log("tts_result", state, model=self.tts.name, latency_s=tts_s,
                  audio_duration_s=audio.size / sr)
        return audio, sr, None
