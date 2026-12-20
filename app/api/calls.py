"""Appels en cours : sessions, file d'exécution unique et envoi des étapes.

Tout ce qui touche un modèle passe par UN seul fil d'exécution : un seul calcul lourd à la fois sur ce PC.
Le garde-fou RAM reste entièrement celui du service.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable

from agent.conversation import Conversation
from agent.evidence import clean_transcript
from agent.voice import NameHints, Speaker, audio_problem, transcript_problem
from api.card import card
from api.events import Emit, ObservedLogger, stage, translate
from voice_secretary.audio import to_mono_float32
from voice_secretary.registry import ModelNotAvailableError
from voice_secretary.resources import AudioRejected, InsufficientMemory, read_audio_file
from voice_secretary.service import LazyModel, Selection, Session, VoiceSecretaryService, VoiceTurn
from voice_secretary.stt.base import STTResult
from voice_secretary.text.normalize import fold

log = logging.getLogger("voice_secretary.api")

MAX_SESSIONS = 8             # au-delà, l'appel le plus ancien est fermé
IDLE_SECONDS = 30 * 60       # appel inactif fermé
MAX_WAITING = 4              # au-delà, refus plutôt qu'une file sans fin
KEPT_REPLIES = 2             # réponses vocales gardées en mémoire par appel (une réponse = plusieurs phrases)


class ApiError(Exception):
    """Erreur prévue : code stable pour l'interface, message lisible en français."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


@dataclass
class Call:
    session: Session
    selection: Selection
    conversation: Conversation
    voice: bool = False                                      # appel parlé : le STT est préparé entre deux tours
    last_used: float = field(default_factory=time.monotonic)
    busy: bool = False
    closing: bool = False
    view: dict[str, Any] | None = None                       # dernier état connu (reprise après une coupure)
    clips: OrderedDict[int, tuple[int, bytes]] = field(default_factory=OrderedDict)   # n° de phrase → (réponse, WAV)
    clip_count: int = 0
    reply_count: int = 0
    #: la personne a parlé pendant la voix : la synthèse s'arrête à la fin de la phrase en cours (la décision, elle, reste)
    hush: threading.Event = field(default_factory=threading.Event)

    @property
    def id(self) -> str:
        return self.session.state.session_id


def wav_bytes(sr: int, audio) -> bytes:
    import soundfile as sf

    out = io.BytesIO()
    sf.write(out, audio, sr, format="WAV", subtype="PCM_16")
    return out.getvalue()


def describe(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, InsufficientMemory):
        return "memory", str(exc)
    if isinstance(exc, AudioRejected):
        return "audio", str(exc)
    if isinstance(exc, ModelNotAvailableError):
        return "model", str(exc)
    log.error("Erreur inattendue pendant un traitement", exc_info=exc)
    return "internal", "Une erreur inattendue s'est produite. Le détail est dans la fenêtre du serveur."


class CallManager:
    def __init__(self, service: VoiceSecretaryService) -> None:
        self.service = service
        self._calls: OrderedDict[str, Call] = OrderedDict()
        self._lock = threading.Lock()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="modeles")
        self._waiting = 0
        self.speaker = Speaker(service)
        self.names = NameHints(json.loads(service.seed_path.read_text(encoding="utf-8"))["customers"])

    # ------------------------------------------------------------------ fil unique
    def _reserve(self) -> None:
        with self._lock:
            if self._waiting >= MAX_WAITING:
                raise ApiError(503, "busy", "Le serveur traite déjà plusieurs demandes. Réessayez dans un instant.")
            self._waiting += 1

    def _submit(self, fn: Callable[[], Any]):
        """À appeler après `_reserve()`."""
        def job():
            try:
                return fn()
            finally:
                with self._lock:
                    self._waiting -= 1
        return self._worker.submit(job)

    async def run(self, fn: Callable[[], Any]) -> Any:
        """Traitement sans étapes (comparaison, libération des modèles)."""
        self._reserve()
        return await asyncio.wrap_future(self._submit(fn))

    # ------------------------------------------------------------------ appels
    def get(self, call_id: str) -> Call:
        self._expire()
        with self._lock:
            call = self._calls.get(call_id)
            if call is None or call.closing:
                raise ApiError(404, "session", "Cet appel est terminé ou inconnu.")
            call.last_used = time.monotonic()
            self._calls.move_to_end(call_id)
            return call

    def count(self) -> int:
        return len(self._calls)

    def _expire(self) -> None:
        now = time.monotonic()
        with self._lock:
            old = [c for c in self._calls.values() if not c.busy and now - c.last_used > IDLE_SECONDS]
        for call in old:
            self.close(call)

    def close(self, call: Call) -> None:
        """Ferme un appel. Un tour en cours se termine d'abord : une décision prise n'est jamais interrompue."""
        with self._lock:
            call.closing = True
            if call.busy or self._calls.pop(call.id, None) is None:
                return
        call.conversation.finish(self.service.logs.redact)
        call.session.store.close()
        call.clips.clear()

    def shutdown(self) -> None:
        self._worker.shutdown(wait=True, cancel_futures=True)
        for call in list(self._calls.values()):
            call.busy = False
            self.close(call)
        self.service.release_all()

    def start(self, selection: Selection, voice: bool = False) -> AsyncIterator[str]:
        self._expire()
        self._reserve()
        try:
            while len(self._calls) >= MAX_SESSIONS:
                oldest = next((c for c in self._calls.values() if not c.busy), None)
                if oldest is None:
                    raise ApiError(503, "busy", "Trop d'appels en cours.")
                self.close(oldest)
            session = self.service.new_session()
        except BaseException:
            with self._lock:
                self._waiting -= 1
            raise
        session.logger = ObservedLogger(session.logger.path, session.logger.session_id)
        call = Call(session, selection, Conversation(session, self.service.faq), voice, busy=True)
        with self._lock:
            self._calls[call.id] = call

        def work(emit: Emit) -> dict[str, Any]:
            emit({"type": "session", "id": call.id})
            if not self.service._is_heavy(("nlu", selection.nlu)):
                self._prepare("nlu", selection.nlu)      # léger et toujours utile : avant les modèles lourds
            text = call.conversation.start(selection.nlu, selection.reply_mode)
            session.history.append({"role": "assistant", "content": text})
            return self._speak(call, emit, None, text, [])

        return self._stream(call, work, opening=True)

    def _begin(self, call: Call) -> None:
        with self._lock:
            if call.busy:
                raise ApiError(409, "busy", "Le message précédent est encore en cours de traitement.")
            if call.closing:
                raise ApiError(404, "session", "Cet appel est terminé ou inconnu.")
            call.busy = True
            call.hush.clear()                                # une interruption ne vaut que pour la réponse en cours
        try:
            self._reserve()
        except ApiError:
            call.busy = False
            raise

    def cancel(self, call: Call) -> bool:
        """Interruption par la voix : plus aucune phrase n'est synthétisée pour cette réponse. Rien n'est annulé côté
        commande : une action déjà exécutée le reste. Renvoie True si une réponse était en cours."""
        call.hush.set()                                      # journalisé par le tour lui-même (tts_result, interrupted)
        return call.busy

    def text(self, call: Call, text: str, heard: bool = True) -> AsyncIterator[str]:
        """Saisie au clavier : tests et secours ; même conversation que la voix."""
        self._begin(call)

        def work(emit: Emit) -> dict[str, Any]:
            emit(stage("understanding", "nlu", call.selection.nlu, self.service.loaded()))
            return self._turn(call, emit, clean_transcript(text), heard, None, {}, [])

        return self._stream(call, work)

    def silence(self, call: Call) -> AsyncIterator[str]:
        """Le client ne dit rien depuis un moment : l'assistante le relance."""
        self._begin(call)

        def work(emit: Emit) -> dict[str, Any]:
            text = call.conversation.silent()
            call.session.history.append({"role": "assistant", "content": text})
            return self._speak(call, emit, None, text, [])

        return self._stream(call, work)

    def audio(self, call: Call, data: bytes, heard: bool = False) -> AsyncIterator[str]:
        """`heard` : la dernière question a été entendue jusqu'au bout. Par défaut non : un « oui » fait alors
        reposer la question au lieu d'exécuter l'action."""
        self._begin(call)
        call.voice = call.conversation.memory.voice = True

        def work(emit: Emit) -> dict[str, Any]:
            # Fichier temporaire supprimé avant la transcription : la voix de la personne n'est jamais conservée.
            fd, path = tempfile.mkstemp(prefix="vs_", suffix=".audio")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                signal, sr = read_audio_file(path, self.service.audio_limits)
            finally:
                os.unlink(path)
            return self._listen(call, emit, to_mono_float32(signal), sr, heard)

        return self._stream(call, work)

    # ------------------------------------------------------------------ un tour (fil des modèles)
    def _listen(self, call: Call, emit: Emit, signal, sr: int, heard: bool) -> dict[str, Any]:
        logger, turn = call.session.logger, call.session.state.turn_index + 1
        seconds = signal.size / sr
        peak = float(abs(signal).max()) if signal.size else 0.0          # aide au réglage du micro ; aucun son gardé
        logger.log("user_audio", turn=turn, duration_s=seconds, sample_rate=sr, question_heard=heard, peak=round(peak, 4))
        warnings: list[str] = []
        problem = audio_problem(signal, sr)
        if problem is None:
            stt, t0 = LazyModel(self.service, "stt", call.selection.stt, warnings), time.perf_counter()
            try:
                result = self.names.transcribe(stt, signal, sr, tuple(call.conversation.memory.expected))
            except Exception as exc:
                logger.log("error", turn=turn, stage="stt", model=stt.name, message=str(exc))
                raise
            timings = {"stt_s": time.perf_counter() - t0}
            problem = transcript_problem(result.text, seconds)
            text = clean_transcript(result.text)
            logger.log("stt_result", turn=turn, model=stt.name, text=result.text, normalized_text=text,
                       latency_s=timings["stt_s"], rejected=problem,
                       **({"confidence": round(reading.confidence, 3), "guided": reading.guided}
                          if (reading := getattr(stt, "last_reading", None)) else {}))
        else:
            result, timings, text = STTResult("", seconds, call.selection.stt), {}, ""
            logger.log("stt_result", turn=turn, model=None, text="", normalized_text="", latency_s=0.0, rejected=problem)
        if problem is not None:
            outcome = call.conversation.not_heard(problem)
            return self._answer(call, emit, outcome, result, timings, warnings)
        reading = getattr(stt, "last_reading", None)
        return self._turn(call, emit, text, heard, result, timings, warnings, reading is None or reading.guided)

    def _turn(self, call: Call, emit: Emit, text: str, heard: bool, stt: STTResult | None, timings: dict[str, float],
              warnings: list[str], name_sure: bool = True) -> dict[str, Any]:
        sel = call.selection
        nlu, generator = LazyModel(self.service, "nlu", sel.nlu, warnings), None
        if sel.reply_mode == "generative":
            real, _ = self.service.get_model("nlu", sel.nlu)
            generator = nlu if hasattr(real, "generate_reply") else None
            if generator is None:
                warnings.append(f"Le modèle {nlu.name} ne reformule pas : réponses composées par Python.")
        outcome = call.conversation.turn(text, nlu, heard, generator, name_sure)
        return self._answer(call, emit, outcome, stt, timings, warnings)

    def _answer(self, call: Call, emit: Emit, turn, stt, timings, warnings) -> dict[str, Any]:
        if turn.client_text:
            call.session.history.append({"role": "user", "content": turn.client_text})
        call.session.history.append({"role": "assistant", "content": turn.reply})
        emit({"type": "card", "card": card(call.session, call.conversation._order())})    # avant la voix, plus lente
        result = VoiceTurn(stt, turn, {**timings, **turn.timings})
        return self._speak(call, emit, result, turn.reply, warnings)

    def _speak(self, call: Call, emit: Emit, result: VoiceTurn | None, text: str,
               warnings: list[str]) -> dict[str, Any]:
        """Voix phrase par phrase : chaque phrase est annoncée dès qu'elle est prête à être jouée."""
        session, model, stats, urls = call.session, call.selection.tts, {}, []
        customer_id = session.state.verified_customer_id
        customer = session.store.get_customer(customer_id) if customer_id else None
        private = frozenset(fold(customer.full_name).split()) if customer else frozenset()
        call.reply_count += 1
        t0 = time.perf_counter()
        try:
            for clip in self.speaker.say(text, model, private, warnings, stats, stop=call.hush.is_set):
                if call.hush.is_set():                       # interrompue pendant la synthèse : phrase jamais envoyée
                    break
                call.clip_count += 1
                call.clips[call.clip_count] = (call.reply_count, wav_bytes(clip.sr, clip.audio))
                urls.append(f"/api/sessions/{call.id}/audio/{call.clip_count}")
                emit({"type": "audio", "url": urls[-1], "text": clip.text, "seconds": round(clip.audio.size / clip.sr, 2)})
            session.logger.log("tts_result", turn=session.state.turn_index, model=model, latency_s=time.perf_counter() - t0,
                               audio_duration_s=stats["audio_s"], first_audio_s=stats.get("first_audio_s"),
                               sentences=stats["sentences"], reused=stats["reused"], interrupted=call.hush.is_set())
        except Exception as exc:                  # le texte reste affiché, l'appel continue
            session.logger.log("error", turn=session.state.turn_index, stage="tts", model=model, message=str(exc))
            warnings.append(f"Synthèse vocale indisponible : {exc}")
        for number in [n for n, (reply, _) in call.clips.items() if reply <= call.reply_count - KEPT_REPLIES]:
            del call.clips[number]
        if result is not None:
            result.timings["tts_s"] = time.perf_counter() - t0
            if "first_audio_s" in stats:
                result.timings["first_audio_s"] = stats["first_audio_s"]
        view = self.service._view(session, result, warnings, text)
        view["audio_urls"] = urls
        view["customer"] = customer.full_name if customer else None
        view["card"] = card(session, call.conversation._order())
        view["question"] = call.conversation.memory.question
        view["help"] = call.conversation.help
        view["selection"] = vars(call.selection).copy()
        return view

    def _prepare(self, kind: str, name: str) -> None:
        """Charge un modèle à l'avance. Refus du garde-fou : le tour qui en a besoin le signalera."""
        try:
            self.service.get_model(kind, name)
        except (InsufficientMemory, ModelNotAvailableError) as exc:
            log.info("%s non préparé : %s", name, exc)
        except Exception:
            log.exception("Préparation impossible : %s", name)

    # ------------------------------------------------------------------ étapes
    def _stream(self, call: Call, work: Callable[[Emit], dict[str, Any]], opening: bool = False) -> AsyncIterator[str]:
        """Lance le travail tout de suite et renvoie ses étapes (une ligne JSON par étape).

        Si le navigateur se déconnecte, le tour va quand même à son terme : `GET /api/sessions/{id}` donne l'état.
        """
        loop, queue = asyncio.get_running_loop(), asyncio.Queue()

        def emit(message: dict[str, Any] | None) -> None:
            try:
                loop.call_soon_threadsafe(queue.put_nowait, message)
            except RuntimeError:          # serveur en cours d'arrêt
                pass

        def listener(event: str, data: dict[str, Any]) -> None:
            for message in translate(event, data, call.selection, self.service.loaded()):
                emit(message)

        def job() -> None:
            failed = False
            call.session.logger.listener = listener
            try:
                call.view = work(emit)
                final = {"type": "done", "view": call.view}
            except Exception as exc:
                failed = True
                code, message = describe(exc)
                final = {"type": "error", "code": code, "message": message}
            finally:
                call.session.logger.listener = None
                with self._lock:
                    call.busy = False
                    call.last_used = time.monotonic()
            if call.closing or (opening and failed):
                self.close(call)
            emit(final)
            emit(None)
            if call.voice and not failed and not call.closing:
                self._prepare("stt", call.selection.stt)      # pendant que la réponse est jouée

        self._submit(job)

        async def lines() -> AsyncIterator[str]:
            while (message := await queue.get()) is not None:
                yield json.dumps(message, ensure_ascii=False) + "\n"

        return lines()
