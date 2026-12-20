"""Un appel : mémoire de la conversation et déroulement d'un tour.

texte du client → vrai NLU → contrôle par la phrase et le contexte → politique Python (src/) → réponse composée.
La politique reste seule à vérifier l'identité et à écrire. Ce qui est journalisé est le résultat brut du modèle,
puis ce qui en a été retenu et pourquoi.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any, Callable

from agent.composer import REWORDABLE, Composer, Reply, faithful
from agent.understanding import AgentDecision, Memory, Reading, clarify, interpret
from voice_secretary.dialogue import templates
from voice_secretary.dialogue.manager import TurnResult
from voice_secretary.dialogue.policy import Decision, DecisionKind as K
from voice_secretary.nlu.base import Intent as I
from voice_secretary.nlu.schema import NLUFormatError
from voice_secretary.orders.faq import FAQ
from voice_secretary.orders.models import Order

#: décisions après lesquelles une modification en cours de précision n'a plus lieu d'être
_CLOSES_CHANGE = {K.CONFIRMATION_REQUIRED, K.EXECUTED, K.REFUSED, K.ACTION_ABANDONED, K.LOCKED, K.GOODBYE}


class Conversation:
    def __init__(self, session, faq: FAQ, clock: Callable[[], datetime] = datetime.now) -> None:
        self.session, self.faq = session, faq
        self.memory = Memory()
        self.private: dict[str, str] = {}        # valeurs personnelles entendues, à effacer du journal en fin d'appel
        self.composer = Composer(session.store, faq, session.state.session_id, clock)

    def _log(self, event: str, **data: Any) -> None:
        self.session.logger.log(event, turn=self.session.state.turn_index, **data)

    def _order(self) -> Order | None:
        """Commande dont on parle, seulement pour un client vérifié qui en est propriétaire."""
        state = self.session.state
        if not state.is_verified or state.current_order_id is None:
            return None
        order = self.session.store.get_order(state.current_order_id)
        return order if order is not None and order.customer_id == state.verified_customer_id else None

    def _say(self, reply: Reply, decision: Decision | None, reference: str, mode: str,
             reading: Reading | None = None) -> None:
        state, m = self.session.state, self.memory
        state.add_turn("assistant", reply.text)
        self._log("assistant_reply", text=reply.text, reference=reference, mode=mode, question=reply.question)
        m.carry = reading.carry if reading else None
        m.question, m.expected, m.offer = reply.question, list(reply.expected), reply.offer
        m.asked_action = state.pending_action.action if reply.question == "confirm" and state.pending_action else None
        m.last_reply, m.last_decision = reply.text, decision if decision and decision.kind is not AgentDecision.INFO \
            else m.last_decision

    def start(self, nlu_name: str, reply_mode: str) -> str:
        self._log("session_start", nlu=nlu_name, reply_mode=reply_mode)
        reply = self.composer.welcome()
        self.memory.contact = None if reply.question == "contact" else True
        self._say(reply, None, reply.text, "composeur")
        return reply.text

    # ------------------------------------------------------------------ tours
    def not_heard(self, reason: str) -> TurnResult:
        """Son inexploitable : on redemande, sans NLU ni politique. Une action en attente le reste, sans être exécutée."""
        self.session.state.add_turn("client", "")
        self.memory.misses += 1
        self.memory.silences = 0
        decision = clarify("audio", detail=reason)
        self._log("policy_decision", decision=decision)
        return self._finish("", None, decision, Reading(), None, None, {}, None)

    def _note_private(self) -> None:
        state = self.session.state
        for key, label in (("nom", "[nom]"), ("code_postal", "[code postal]")):
            if value := state.identity_slots.get(key):
                self.private[value] = label
                if key == "nom":
                    self.private |= {word: label for word in value.split() if len(word) > 2}
        if (order := self._order()) is not None:
            self.private[order.delivery_address] = "[adresse]"
            customer = self.session.store.get_customer(order.customer_id)
            self.private |= {customer.postal_code: "[code postal]", customer.first_name: "[nom]", customer.last_name: "[nom]"}

    def finish(self, redact: bool) -> None:
        """Fin d'appel : le journal garde les décisions et les durées, plus l'identité."""
        self._log("session_end")
        if redact:
            self._note_private()
            self.session.logger.redact(self.private)

    def silent(self) -> str:
        """Le client ne dit rien : relance de plus en plus concrète. Ni tour, ni essai, ni changement d'état."""
        self.memory.silences += 1
        self._log("policy_decision", decision=clarify("silence", relance=self.memory.silences))
        reply = self.composer.silence(self.session.state, self.memory)
        self._say(reply, None, reply.text, "composeur")
        return reply.text

    @property
    def help(self) -> str | None:
        """Aide à montrer : « keyboard » ouvre le clavier ; « pause » coupe aussi le micro, pour ne pas tourner en rond."""
        m = self.memory
        if m.silences >= 3 or (m.voice and m.misses >= 4):
            return "pause"
        identity = not self.session.state.is_verified and max(m.tries.values(), default=0) >= 3
        return "keyboard" if m.silences >= 2 or m.misses >= 3 or identity else None

    def turn(self, text: str, nlu, heard: bool = True, generator=None, name_sure: bool = True) -> TurnResult:
        state, timings = self.session.state, {}
        state.add_turn("client", text)
        self.memory.silences = 0
        t0 = time.perf_counter()
        raw, error = None, None
        try:
            raw = nlu.understand(text, state)
        except NLUFormatError as exc:
            error = str(exc)
        except Exception as exc:                  # ex. RAM insuffisante : tour annulé, état inchangé
            self._log("error", stage="nlu", model=nlu.name, message=str(exc))
            state.history.pop()
            raise
        timings["nlu_s"] = time.perf_counter() - t0

        reading = Reading(decision=clarify("non_compris")) if raw is None else \
            interpret(text, raw, state, self.memory, self._order(), self.faq, heard, name_sure)
        self._log("nlu_result", model=nlu.name, text=text, result=raw, error=error, latency_s=timings["nlu_s"],
                  retained=reading.proposal, notes=reading.notes, question_heard=heard)

        pending, deferred = state.pending_action, state.deferred_request
        if reading.contact is not None:
            self.memory.contact = reading.contact
        elif self.memory.contact is None and reading.proposal is not None:
            self.memory.contact = True            # le client a pris la main (demande, identité) : on ne repose pas la question
        self._note_private()
        if reading.drop_deferred:                 # ne fait que renoncer : aucun droit n'est accordé
            state.deferred_request = None
            self.memory.partial, self.memory.need, self.memory.focus = {}, None, None
        if reading.correct:
            decision = self.session.policy.correct_identity(reading.correct, state)
        else:
            decision = reading.decision or self.session.policy.handle(reading.proposal, state)
        self._log("policy_decision", decision=decision)
        if decision.kind is K.NEED_INFO and decision.identity_verified_now and deferred is not None \
                and deferred.intent is I.MODIFIER_COMMANDE:
            self.memory.partial = dict(deferred.slots)          # ce que le client avait déjà précisé avant la vérification
        if decision.kind is K.EXECUTED:
            self._log("order_action", **decision.data)
        abandoned = pending.action if pending is not None and decision.pending_abandoned else None
        return self._finish(text, raw, decision, reading, abandoned, generator, timings, error)

    def _finish(self, text, raw, decision, reading, abandoned, generator, timings, error) -> TurnResult:
        state, m = self.session.state, self.memory
        self._remember(decision, reading)
        self._note_private()
        focus = reading.focus or m.focus
        try:
            reply = self.composer.compose(decision, text, state, m, self._order(), focus, reading.offer, abandoned)
        except Exception as exc:                  # la décision est prise : elle doit toujours être annoncée
            self._log("error", stage="composer", message=f"{type(exc).__name__}: {exc}")
            reply = Reply(templates.render(decision), "confirm" if decision.kind is K.CONFIRMATION_REQUIRED else None)
        if decision.kind is K.ORDER_INFO:
            m.focus = None
        reference, mode = reply.text, "composeur"
        if generator is not None and decision.kind in REWORDABLE and abandoned is None:
            t0 = time.perf_counter()
            try:
                generated = generator.generate_reply(text, reference).strip()
                if faithful(reference, generated):
                    reply.text, mode = generated, "reformulation vérifiée"
                else:
                    self._log("error", stage="reformulation", message="Reformulation refusée : faits différents.",
                              text=generated)
            except Exception as exc:
                self._log("error", stage="reformulation", message=str(exc))
            timings["reply_s"] = time.perf_counter() - t0
        self._say(reply, decision, reference, mode, reading)
        return TurnResult(text, reading.proposal or raw, decision, reply.text, reference, timings, error)

    def _remember(self, decision: Decision, reading: Reading) -> None:
        m, proposal = self.memory, reading.proposal
        understood = decision.kind not in (AgentDecision.CLARIFY, K.ASK_REPHRASE) or \
            decision.data.get("raison") in ("remerciement", "apres_identite", "proposition_refusee", "je_vous_ecoute", "demande_abandonnee", "action_niee")
        asked_again = decision.data.get("manquants", []) if decision.kind is K.ASK_IDENTITY else \
            [decision.data.get("slot")] if decision.kind is K.ASK_REPHRASE else \
            decision.data.get("attendu") or [] if decision.data.get("raison") == "nombre_illisible" else []
        if decision.kind is K.ASK_IDENTITY and proposal is not None and \
                {k.value for k in proposal.slots} & {"numero_commande", "nom", "code_postal"}:
            asked_again = []                      # une information vient d'être donnée : l'autre n'est pas un échec
        for name in asked_again:
            if name in m.expected or name in reading.correct:
                m.tries[name] += 1
        if understood:
            m.misses = 0
        elif decision.data.get("raison") == "non_compris" or decision.kind is K.ASK_REPHRASE:
            m.misses += 1
        if reading.focus and decision.kind is not K.ORDER_INFO:
            m.focus = reading.focus               # question à traiter après la vérification d'identité
        if decision.kind is K.NEED_INFO and proposal is not None and proposal.intent is I.MODIFIER_COMMANDE:
            m.partial, m.need = dict(proposal.slots), decision.data
        elif decision.kind is K.NEED_INFO and decision.identity_verified_now:
            m.need = decision.data                # modification demandée avant la vérification d'identité
        elif decision.kind in _CLOSES_CHANGE:
            keep = decision.data.get("raison") == "quantite_invalide" and proposal is not None
            m.partial = {k: v for k, v in proposal.slots.items() if k.value != "nouvelle_valeur"} if keep else {}
            m.need = {"manquants": ["nouvelle_valeur"]} if keep else None
