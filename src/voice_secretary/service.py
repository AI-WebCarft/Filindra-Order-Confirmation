"""Service applicatif derrière l'interface Gradio (testable sans navigateur).

- Une session = un état de dialogue + une base de commandes EN MÉMOIRE (copie du fichier de
  démonstration) + un journal JSONL. Rien n'est partagé entre deux conversations.
- Modèles chargés à la demande, au moment où l'étape en a besoin (STT, puis compréhension, puis TTS).
  Un modèle « lourd » chasse les autres modèles lourds (`max_heavy_models`, 1 par défaut) ; les modèles
  légers (NLU scratch) restent chargés. Avant chaque chargement, la RAM libre est contrôlée : refus propre
  plutôt que saturation (8 Go de RAM sur le PC de démonstration, docs/RAPPORT_PC.md).
- Si un modèle choisi n'est pas disponible (ex. modèle scratch pas encore entraîné), le modèle
  pré-entraîné par défaut est utilisé et un avertissement est renvoyé : la démo reste fonctionnelle.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from voice_secretary import registry, resources
from voice_secretary.config import Config, load_config
from voice_secretary.dialogue.manager import DialogueManager
from voice_secretary.dialogue.policy import DecisionKind, SecurityPolicy
from voice_secretary.dialogue.state import DialogueState
from voice_secretary.logging_utils import SessionLogger
from voice_secretary.orders.faq import FAQ
from voice_secretary.orders.store import OrderStore
from voice_secretary.pipeline import PipelineResult, VoicePipeline

ModelFactory = Callable[[str, str], Any]

FALLBACKS = {"stt": "whisper-base", "nlu": "qwen2.5-0.5b", "tts": "mms-tts-fra"}


class LazyModel:
    """Remplace un modèle dans le pipeline : il n'est chargé (ou rechargé) qu'à l'appel d'une méthode."""

    def __init__(self, service: "VoiceSecretaryService", kind: str, name: str, warnings: list[str]) -> None:
        self._service, self._kind, self._warnings = service, kind, warnings
        self.name = name

    def __getattr__(self, attr: str):
        model, warning = self._service.get_model(self._kind, self.name)
        if warning and warning not in self._warnings:
            self._warnings.append(warning)
        self.name = model.name
        return getattr(model, attr)


@dataclass
class Session:
    state: DialogueState
    store: OrderStore
    policy: SecurityPolicy
    logger: SessionLogger
    history: list[dict] = field(default_factory=list)   # format « messages » de gr.Chatbot


@dataclass
class Selection:
    stt: str
    nlu: str
    tts: str
    reply_mode: str = "templates"


class VoiceSecretaryService:
    def __init__(self, config: Config | None = None, model_factory: ModelFactory | None = None,
                 available_gb: Callable[[], float] = resources.available_gb) -> None:
        self.config = config or load_config()
        self._factory = model_factory or (lambda kind, name: registry.create(kind, name))
        self._models: dict[tuple[str, str], Any] = {}
        self._lock = threading.RLock()
        self.settings = resources.Settings.from_config(self.config)
        self._available = available_gb
        self._threads_set = False
        self.audio_limits = resources.AudioLimits(max_seconds=self.config.max_input_seconds,
                                                  max_bytes=int(self.settings.max_upload_mb * 1024 * 1024))
        self.faq = FAQ.from_json(self.config.data_dir / "faq" / "faq_fr.json")
        self.seed_path = self.config.data_dir / "orders" / "orders_seed.json"

    # ------------------------------------------------------------------ modèles
    def model_choices(self, kind: str) -> list[tuple[str, str]]:
        """(libellé, nom) pour les listes déroulantes, avec la disponibilité réelle."""
        out = []
        for spec in registry.list_models(kind):
            tag = "pré-entraîné" if spec.family == "pretrained" else "from scratch"
            ok = registry.is_available(kind, spec.name)
            label = f"{spec.name} ({tag})" + ("" if ok else f" – étape {spec.step}, non disponible")
            out.append((label, spec.name))
        return out

    def ram_gb(self, kind: str, name: str) -> float:
        try:
            return registry.get_spec(kind, name).ram_gb
        except registry.ModelNotAvailableError:
            return 0.5

    def _is_heavy(self, key: tuple[str, str]) -> bool:
        return self.ram_gb(*key) > self.settings.light_model_gb

    def loaded(self) -> list[tuple[str, str]]:
        return list(self._models)

    def _unload(self, key: tuple[str, str]) -> None:
        model = self._models.pop(key)
        close = getattr(model, "close", None)
        if callable(close):
            close()
        model.__dict__.clear()          # coupe aussi les références internes (poids, caches)
        del model
        resources.release()

    def release_heavy(self) -> None:
        """Décharge tous les modèles lourds (les légers restent)."""
        with self._lock:
            for key in [k for k in self._models if self._is_heavy(k)]:
                self._unload(key)

    def release_all(self) -> None:
        with self._lock:
            for key in list(self._models):
                self._unload(key)

    def _load(self, kind: str, name: str) -> Any:
        key = (kind, name)
        if key in self._models:
            return self._models[key]
        if self._is_heavy(key):
            heavy = [k for k in self._models if self._is_heavy(k)]
            for old in heavy[: max(0, len(heavy) - self.settings.max_heavy_models + 1)]:
                self._unload(old)
        resources.require_memory(self.ram_gb(kind, name), self.settings.ram_margin_gb, self._available)
        if not self._threads_set:
            resources.limit_threads(self.settings.torch_threads)
            self._threads_set = True
        self._models[key] = self._factory(kind, name)
        return self._models[key]

    def get_model(self, kind: str, name: str) -> tuple[Any, str | None]:
        """Renvoie (modèle, avertissement). Repli sur le modèle pré-entraîné si besoin.
        Lève resources.InsufficientMemory si la RAM libre ne suffit pas."""
        with self._lock:
            try:
                return self._load(kind, name), None
            except registry.ModelNotAvailableError as exc:
                fallback = FALLBACKS[kind]
                if name == fallback:
                    raise
                return self._load(kind, fallback), f"{exc} Repli sur {fallback}."

    # ------------------------------------------------------------------ sessions
    def new_session(self) -> Session:
        state = DialogueState()
        store = OrderStore.from_seed(self.seed_path)
        logger = SessionLogger(
            self.config.logs_dir / self.config.session_log_name.format(session_id=state.session_id),
            state.session_id,
        )
        return Session(state, store, SecurityPolicy(store, self.faq), logger)

    def _pipeline(self, session: Session, sel: Selection, need_stt: bool) -> tuple[VoicePipeline, list[str]]:
        warnings: list[str] = []
        nlu = LazyModel(self, "nlu", sel.nlu, warnings)
        stt = LazyModel(self, "stt", sel.stt, warnings) if need_stt else None
        tts = LazyModel(self, "tts", sel.tts, warnings)
        generator = None
        if sel.reply_mode == "generative":
            real, w = self.get_model("nlu", sel.nlu)
            warnings += [w] if w else []
            generator = nlu if hasattr(real, "generate_reply") else None
            nlu.name = real.name
        mode = "generative" if generator is not None else "templates"
        if sel.reply_mode == "generative" and generator is None:
            warnings.append(f"Le modèle {nlu.name} ne génère pas de texte : réponses par gabarits.")
        manager = DialogueManager(nlu, session.policy, session.logger, mode, generator)
        return VoicePipeline(stt, manager, tts, self.config.max_input_seconds), warnings

    def start(self, session: Session, sel: Selection) -> dict:
        pipe, warnings = self._pipeline(session, sel, need_stt=False)
        welcome = pipe.manager.start(session.state)
        audio, sr, err = pipe.speak(welcome, session.state)
        session.history.append({"role": "assistant", "content": welcome})
        return self._view(session, None, audio, sr, warnings + ([f"TTS : {err}"] if err else []), welcome)

    def handle_audio_file(self, session: Session, path, sel: Selection) -> dict:
        """Fichier reçu de Gradio : taille et en-tête vérifiés AVANT décodage (resources.read_audio_file)."""
        audio, sr = resources.read_audio_file(path, self.audio_limits)
        return self.handle_audio(session, audio, sr, sel)

    def handle_audio(self, session: Session, audio: np.ndarray, sr: int, sel: Selection) -> dict:
        pipe, warnings = self._pipeline(session, sel, need_stt=True)
        result = pipe.process_audio(audio, sr, session.state)
        return self._after_turn(session, result, warnings)

    def handle_text(self, session: Session, text: str, sel: Selection) -> dict:
        pipe, warnings = self._pipeline(session, sel, need_stt=False)
        result = pipe.process_text(text, session.state)
        return self._after_turn(session, result, warnings)

    def _after_turn(self, session: Session, result: PipelineResult, warnings: list[str]) -> dict:
        turn = result.turn
        session.history.append({"role": "user", "content": turn.client_text})
        session.history.append({"role": "assistant", "content": turn.reply})
        if result.tts_error:
            warnings.append(f"Synthèse vocale indisponible : {result.tts_error}")
        return self._view(session, result, result.reply_audio, result.reply_sr, warnings, turn.reply)

    # ------------------------------------------------------------------ comparaison en direct
    def compare_nlu(self, text: str, model_names: list[str]) -> list[dict]:
        """Même phrase, plusieurs modèles de compréhension : proposition, décision Python, latence.
        Chaque modèle est évalué sur une session neuve (base en mémoire), sans rien modifier ailleurs."""
        import time

        from voice_secretary.nlu.schema import NLUFormatError

        rows = []
        for name in model_names:
            try:
                model, warning = self.get_model("nlu", name)
            except (registry.ModelNotAvailableError, resources.InsufficientMemory) as exc:
                rows.append({"modele": name, "erreur": str(exc)})
                continue
            session = self.new_session()
            t0 = time.perf_counter()
            try:
                proposal = model.understand(text, session.state)
                error = None
            except NLUFormatError as exc:
                proposal, error = None, str(exc)
            latency = time.perf_counter() - t0
            decision = session.policy.handle(proposal, session.state) if proposal else None
            rows.append({
                "modele": model.name,
                "demande": name,
                "avertissement": warning,
                "intention": proposal.intent.value if proposal else None,
                "slots": {k.value: v for k, v in proposal.slots.items()} if proposal else {},
                "confiance": proposal.confidence if proposal else None,
                "decision_python": decision.kind.value if decision else "reformuler",
                "erreur": error,
                "latence_s": round(latency, 3),
            })
            session.store.close()
            del model
            self.release_heavy()        # Qwen n'est jamais gardé après une comparaison
        return rows

    # ------------------------------------------------------------------ affichage
    def _view(self, session: Session, result: PipelineResult | None, audio, sr, warnings, reply) -> dict:
        state = session.state
        view: dict[str, Any] = {
            "history": list(session.history),
            "reply": reply,
            "audio": (sr, audio) if audio is not None else None,
            "warnings": [w for w in warnings if w],
            "transcript": "",
            "proposal": {},
            "decision": {},
            "timings": {},
            "security": {
                "client_verifie": state.verified_customer_id,
                "echecs_identite": state.verification_failures,
                "verrouille": state.is_locked,
                "action_en_attente": (
                    {"commande": state.pending_action.action.order_id,
                     "action": state.pending_action.action.action_type.value,
                     "nouvelle_valeur": state.pending_action.action.new_value}
                    if state.pending_action else None
                ),
            },
            "order": None,
            "audit": session.store.audit_entries(),
            "session_id": state.session_id,
        }
        if state.current_order_id is not None and state.is_verified:
            order = session.store.get_order(state.current_order_id)
            if order is not None and order.customer_id == state.verified_customer_id:
                view["order"] = order.to_public_dict()
        if result is not None and result.turn is not None:
            t = result.turn
            view["transcript"] = result.stt.text if result.stt else t.client_text
            p = t.proposal
            view["proposal"] = (
                {"modele": p.model_name, "intention": p.intent.value,
                 "slots": {k.value: v for k, v in p.slots.items()}}
                if p else {"erreur": t.error}
            )
            view["decision"] = {"type": t.decision.kind.value, **t.decision.data}
            view["timings"] = {k: round(v, 2) for k, v in result.timings.items()}
            view["executed"] = t.decision.kind is DecisionKind.EXECUTED
        return view
