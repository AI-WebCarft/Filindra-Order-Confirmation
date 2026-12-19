"""Gestionnaire de dialogue MINIMAL, réservé à l'évaluation : il mesure un modèle de compréhension seul, sans la couche
de contrôle de `app/agent` que l'application ajoute. L'application, elle, utilise `agent.conversation.Conversation`.

texte du client → proposition du modèle → décision Python → réponse.

Configurations (§2.7) :
- "templates" : réponse par gabarits (configs B et A1 – seule la compréhension change) ;
- "generative" : réponse reformulée par le LLM à partir de la réponse de référence (config A2).
  Si la génération échoue ou est vide, on revient au gabarit.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal, Protocol

from voice_secretary.dialogue import templates
from voice_secretary.dialogue.policy import Decision, DecisionKind, SecurityPolicy
from voice_secretary.dialogue.state import DialogueState
from voice_secretary.logging_utils import SessionLogger
from voice_secretary.nlu.base import NLUModel, NLUResult
from voice_secretary.nlu.schema import NLUFormatError

ReplyMode = Literal["templates", "generative"]


class ReplyGenerator(Protocol):
    def generate_reply(self, client_text: str, reference_reply: str) -> str: ...


@dataclass
class TurnResult:
    client_text: str
    proposal: NLUResult | None
    decision: Decision
    reply: str
    reference_reply: str            # réponse du gabarit (identique à `reply` en mode "templates")
    timings: dict[str, float] = field(default_factory=dict)
    error: str | None = None


class DialogueManager:
    def __init__(self, nlu: NLUModel, policy: SecurityPolicy, logger: SessionLogger | None = None,
                 reply_mode: ReplyMode = "templates", reply_generator: ReplyGenerator | None = None) -> None:
        if reply_mode == "generative" and reply_generator is None:
            raise ValueError("Le mode « generative » exige un générateur de réponse (ex. QwenNLU).")
        self.nlu = nlu
        self.policy = policy
        self.logger = logger
        self.reply_mode = reply_mode
        self.reply_generator = reply_generator

    def _log(self, event: str, state: DialogueState, **data) -> None:
        if self.logger is not None:
            self.logger.log(event, turn=state.turn_index, **data)

    def start(self, state: DialogueState) -> str:
        self._log("session_start", state, nlu=self.nlu.name, reply_mode=self.reply_mode)
        state.add_turn("assistant", templates.WELCOME)
        self._log("assistant_reply", state, text=templates.WELCOME, reference=templates.WELCOME,
                  mode="templates")
        return templates.WELCOME

    def handle_text(self, text: str, state: DialogueState) -> TurnResult:
        timings: dict[str, float] = {}
        state.add_turn("client", text)

        t0 = time.perf_counter()
        proposal, error = None, None
        try:
            proposal = self.nlu.understand(text, state)
        except NLUFormatError as exc:
            error = str(exc)
        except Exception as exc:        # ex. RAM insuffisante : tour annulé, journalisé, état inchangé
            self._log("error", state, stage="nlu", model=self.nlu.name, message=str(exc))
            state.history.pop()
            raise
        timings["nlu_s"] = time.perf_counter() - t0
        self._log("nlu_result", state, model=self.nlu.name, text=text, result=proposal,
                  error=error, latency_s=timings["nlu_s"])

        if proposal is None:
            decision = Decision(DecisionKind.ASK_REPHRASE, {"raison": "sortie_modele_invalide"})
        else:
            decision = self.policy.handle(proposal, state)
        self._log("policy_decision", state, decision=decision)
        if decision.kind is DecisionKind.EXECUTED:
            self._log("order_action", state, **decision.data)

        reference = templates.render(decision)
        reply = reference
        if self.reply_mode == "generative":
            t1 = time.perf_counter()
            try:
                generated = self.reply_generator.generate_reply(text, reference).strip()
            except Exception as exc:  # la démo ne doit jamais s'arrêter sur une erreur de génération
                generated, error = "", f"generation: {exc}"
            timings["reply_s"] = time.perf_counter() - t1
            reply = generated or reference

        state.add_turn("assistant", reply)
        self._log("assistant_reply", state, text=reply, reference=reference, mode=self.reply_mode)
        return TurnResult(text, proposal, decision, reply, reference, timings, error)
