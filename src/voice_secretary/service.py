"""Service applicatif derrière l'interface (testable sans navigateur).

- Une session = un état de dialogue + une connexion à la base des commandes + un journal JSONL.
  La base est un fichier SQLite (`paths.orders_db`) : une commande annulée le reste à l'appel suivant.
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

from voice_secretary import registry, resources
from voice_secretary.config import Config, load_config
from voice_secretary.dialogue.manager import TurnResult
from voice_secretary.dialogue.policy import DecisionKind, SecurityPolicy
from voice_secretary.dialogue.state import DialogueState
from voice_secretary.logging_utils import LogPolicy, SessionLogger, purge_logs
from voice_secretary.orders.faq import FAQ
from voice_secretary.orders.store import OrderStore
from voice_secretary.stt.base import STTResult

ModelFactory = Callable[[str, str], Any]

#: la transcription n'a pas de repli : remplacer un modèle par l'autre sans le dire fausserait la comparaison
FALLBACKS = {"nlu": "qwen2.5-0.5b", "tts": "mms-tts-fra"}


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
    history: list[dict] = field(default_factory=list)   # messages affichés : {"role", "content"}


@dataclass
class VoiceTurn:
    """Un tour terminé : transcription éventuelle, décision, durées de chaque étape."""

    stt: STTResult | None
    turn: TurnResult
    timings: dict[str, float] = field(default_factory=dict)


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
        self.logs = LogPolicy.from_config(self.config)
        purge_logs(self.config.logs_dir, self.logs.keep_days)

    # ------------------------------------------------------------------ modèles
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
        elif self._available() < self.ram_gb(*key) + self.settings.ram_margin_gb:
            self.release_heavy()        # un modèle léger manque de place : on libère, la marge reste la même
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
                fallback = FALLBACKS.get(kind)
                if fallback is None or name == fallback:
                    raise
                return self._load(kind, fallback), f"{exc} Repli sur {fallback}."

    # ------------------------------------------------------------------ sessions
    def new_session(self, persistent: bool = True) -> Session:
        """`persistent=False` : copie en mémoire, pour un essai qui ne doit rien changer."""
        state = DialogueState()
        store = OrderStore.open(self.seed_path, self.config.orders_db) if persistent else OrderStore.from_seed(self.seed_path)
        logger = SessionLogger(
            self.config.logs_dir / self.config.session_log_name.format(session_id=state.session_id),
            state.session_id,
        )
        return Session(state, store, SecurityPolicy(store, self.faq), logger)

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
            session = self.new_session(persistent=False)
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
    def _view(self, session: Session, result: VoiceTurn | None, warnings, reply) -> dict:
        state = session.state
        view: dict[str, Any] = {
            "history": list(session.history),
            "reply": reply,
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
            "audit": session.store.audit_entries(state.session_id),
            "session_id": state.session_id,
        }
        if state.current_order_id is not None and state.is_verified:
            order = session.store.get_order(state.current_order_id)
            if order is not None and order.customer_id == state.verified_customer_id:
                view["order"] = order.to_public_dict()
        if result is not None:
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
