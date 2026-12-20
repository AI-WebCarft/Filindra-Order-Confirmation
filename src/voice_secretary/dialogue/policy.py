"""Politique de sécurité : le modèle propose, Python décide (§2.3).

`SecurityPolicy.handle(proposal, state)` reçoit la proposition d'un modèle de compréhension
(`NLUResult`) et renvoie une `Decision` structurée. C'est le SEUL code qui :
- marque un client comme vérifié ;
- met une action en attente de confirmation ;
- délivre une `Approval` et appelle `OrderStore.apply`.

Contrôles, dans l'ordre, à chaque tour :
1. format (schéma strict des slots)      4. changement demandé valide
2. identité (n° + nom + code postal)     5. confirmation explicite (« oui » au tour suivant)
   relue puis confirmée par le client
3. statut (matrice de transitions)       6. traçabilité (journal d'audit du stockage)

La formulation des réponses (gabarits, Qwen) arrive à l'étape 2 : ici, uniquement des décisions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from voice_secretary.dialogue.state import MAX_VERIFICATION_FAILURES, DialogueState, PendingAction
from voice_secretary.nlu.base import Intent, NLUResult, SlotType
from voice_secretary.orders.actions import REQUIRED_CHECKS, ActionType, Approval, ConcurrentChangeError, OrderAction
from voice_secretary.orders.faq import FAQ
from voice_secretary.orders.models import DELIVERY_SLOTS, MAX_QUANTITY, MIN_QUANTITY, Order
from voice_secretary.orders.rules import MODIFICATIONS, available_actions, check_transition
from voice_secretary.orders.store import OrderStore
from voice_secretary.text.normalize import fold


class DecisionKind(str, Enum):
    GREETING = "salutation"
    GOODBYE = "au_revoir"
    OFF_TOPIC = "hors_sujet"
    FAQ_ANSWER = "reponse_faq"
    FAQ_UNKNOWN = "faq_inconnue"
    ASK_REPHRASE = "reformuler"                    # proposition du modèle invalide (contrôle 1)
    ASK_IDENTITY = "demander_identite"             # contrôle 2 : informations manquantes
    IDENTITY_CHECK = "identite_a_confirmer"        # les 3 informations sont relues ; rien n'est encore vérifié
    IDENTITY_CORRECTION = "identite_a_corriger"    # le client dit que la relecture est inexacte
    IDENTITY_FAILED = "identite_refusee"
    IDENTITY_VERIFIED = "identite_verifiee"
    LOCKED = "verrouille"                          # 3 échecs d'identité
    NEED_INFO = "information_manquante"
    ORDER_INFO = "info_commande"
    REFUSED = "refus"                              # contrôles 3 ou 4
    CONFIRMATION_REQUIRED = "confirmation_demandee"  # contrôle 5
    EXECUTED = "action_executee"
    ACTION_ABANDONED = "action_abandonnee"
    NOTHING_PENDING = "rien_a_confirmer"


@dataclass(frozen=True)
class Decision:
    kind: DecisionKind
    data: dict[str, Any] = field(default_factory=dict)
    identity_verified_now: bool = False   # l'identité vient d'être vérifiée à ce tour
    pending_abandoned: bool = False       # une action en attente a été annulée à ce tour


_ORDER_INTENTS = {
    Intent.STATUT_COMMANDE, Intent.CONFIRMER_COMMANDE, Intent.ANNULER_COMMANDE, Intent.MODIFIER_COMMANDE,
}
_IDENTITY_SLOTS = (SlotType.NUMERO_COMMANDE, SlotType.NOM, SlotType.CODE_POSTAL)

_FIELD_NAMES = {ActionType.MODIFY_ADDRESS: "adresse", ActionType.MODIFY_SLOT: "creneau", ActionType.MODIFY_QUANTITY: "quantite"}

_FIELD_ALIASES: dict[str, ActionType] = {
    "adresse": ActionType.MODIFY_ADDRESS,
    "adresse de livraison": ActionType.MODIFY_ADDRESS,
    "adresse livraison": ActionType.MODIFY_ADDRESS,
    "creneau": ActionType.MODIFY_SLOT,
    "creneau de livraison": ActionType.MODIFY_SLOT,
    "horaire": ActionType.MODIFY_SLOT,
    "horaire de livraison": ActionType.MODIFY_SLOT,
    "heure de livraison": ActionType.MODIFY_SLOT,
    "quantite": ActionType.MODIFY_QUANTITY,
    "nombre": ActionType.MODIFY_QUANTITY,
}
_SLOT_ALIASES = {
    "matin": "matin",
    "le matin": "matin",
    "apres midi": "apres-midi",
    "l apres midi": "apres-midi",
    "aprem": "apres-midi",
    "soir": "soiree",
    "soiree": "soiree",
    "le soir": "soiree",
    "en soiree": "soiree",
}
_SMALL_NUMBERS = {
    "un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5,
    "six": 6, "sept": 7, "huit": 8, "neuf": 9, "dix": 10,
}
_NAME_RE = re.compile(r"^[A-Za-zÀ-ÖØ-öø-ÿ' \-]{2,60}$")
_ADDRESS_RE = re.compile(r"^(?=.*\d)(?=.*\b\d{5}\b)[\wÀ-ÖØ-öø-ÿ' ,.\-]{15,150}$")


class InvalidProposal(ValueError):
    def __init__(self, slot: SlotType, reason: str) -> None:
        super().__init__(f"{slot.value}: {reason}")
        self.slot = slot
        self.reason = reason


# ---------------------------------------------------------------------- contrôle 1 : format
def normalize_slots(proposal: NLUResult) -> dict[SlotType, str]:
    """Valide et normalise les slots proposés. Lève `InvalidProposal` au premier slot invalide."""
    if not isinstance(proposal.intent, Intent):
        raise InvalidProposal(SlotType.SUJET, "intention hors liste")
    clean: dict[SlotType, str] = {}
    for slot, raw in proposal.slots.items():
        if not isinstance(slot, SlotType):
            raise InvalidProposal(SlotType.SUJET, f"slot inconnu {slot!r}")
        value = str(raw).strip()
        if not value:
            continue
        if slot is SlotType.NUMERO_COMMANDE:
            digits = re.sub(r"[\s#]", "", value)
            if not digits.isdigit() or not 1 <= len(digits) <= 8:
                raise InvalidProposal(slot, "numéro de commande non numérique")
            value = str(int(digits))
        elif slot is SlotType.CODE_POSTAL:
            digits = re.sub(r"\s", "", value)
            if not re.fullmatch(r"\d{5}", digits):
                raise InvalidProposal(slot, "code postal attendu sur 5 chiffres")
            value = digits
        elif slot is SlotType.NOM:
            if not _NAME_RE.match(value):
                raise InvalidProposal(slot, "nom invalide")
        elif len(value) > 200:
            raise InvalidProposal(slot, "valeur trop longue")
        clean[slot] = value
    return clean


def _valid_slots(proposal: NLUResult, exclude: SlotType) -> dict[SlotType, str]:
    """Slots individuellement valides d'une proposition rejetée (le slot fautif est exclu)."""
    valid: dict[SlotType, str] = {}
    for slot, value in proposal.slots.items():
        if slot is exclude or not isinstance(slot, SlotType):
            continue
        try:
            valid.update(normalize_slots(NLUResult(intent=proposal.intent, slots={slot: value})))
        except InvalidProposal:
            continue
    return valid


def _parse_quantity(value: str) -> int | None:
    v = fold(value)
    if v.isdigit():
        return int(v)
    return _SMALL_NUMBERS.get(v)


# ---------------------------------------------------------------------- politique
class SecurityPolicy:
    def __init__(self, store: OrderStore, faq: FAQ) -> None:
        self.store = store
        self.faq = faq

    # point d'entrée unique
    def handle(self, proposal: NLUResult, state: DialogueState) -> Decision:
        try:
            slots = normalize_slots(proposal)
        except InvalidProposal as exc:
            # La proposition est rejetée (aucune action, aucune vérification). On garde seulement les
            # AUTRES informations d'identité bien formées de la phrase, pour que le client n'ait à
            # répéter que la valeur mal comprise (ex. code postal mal transcrit).
            if not state.is_verified and not state.is_locked:
                self._collect_identity(_valid_slots(proposal, exclude=exc.slot), state)
            return Decision(DecisionKind.ASK_REPHRASE, {"slot": exc.slot.value, "raison": exc.reason})

        # Contrôle 2 : réponse à la relecture de l'identité. Rien n'est comparé à la base avant ce « oui » : une erreur
        # de transcription ne coûte donc aucun essai, et la relecture ne révèle rien à un fraudeur.
        if state.identity_review is not None and not state.is_verified and not state.is_locked:
            if proposal.intent is Intent.AFFIRMER:
                return self._verify_reviewed(state)
            if proposal.intent is Intent.NIER:
                state.identity_review = None
                return Decision(DecisionKind.IDENTITY_CORRECTION)

        # Contrôle 5 : une action en attente n'est exécutée que sur un « oui » au tour suivant.
        abandoned = False
        if state.pending_action is not None:
            if proposal.intent is Intent.AFFIRMER:
                return self._execute_pending(state, proposal.model_name)
            state.pending_action = None
            abandoned = True
            if proposal.intent is Intent.NIER:
                return Decision(DecisionKind.ACTION_ABANDONED, pending_abandoned=True)

        decision = self._route(proposal, slots, state)
        if abandoned:
            decision = Decision(decision.kind, decision.data, decision.identity_verified_now, True)
        return decision

    def _route(self, proposal: NLUResult, slots: dict[SlotType, str], state: DialogueState) -> Decision:
        intent = proposal.intent
        if intent in (Intent.AFFIRMER, Intent.NIER):
            return Decision(DecisionKind.NOTHING_PENDING)
        if intent is Intent.SALUTATION:
            return Decision(DecisionKind.GREETING)
        if intent is Intent.AU_REVOIR:
            return Decision(DecisionKind.GOODBYE)
        if intent is Intent.HORS_SUJET:
            return Decision(DecisionKind.OFF_TOPIC)
        if intent is Intent.QUESTION_FAQ:
            entry = self.faq.answer(slots.get(SlotType.SUJET, ""))
            if entry is None:
                return Decision(DecisionKind.FAQ_UNKNOWN)
            return Decision(DecisionKind.FAQ_ANSWER, {"faq_id": entry.entry_id, "reponse": entry.answer})
        if intent is Intent.FOURNIR_IDENTITE:
            return self._handle_identity(slots, state)
        if intent in _ORDER_INTENTS:
            return self._handle_order_request(proposal, slots, state)
        return Decision(DecisionKind.OFF_TOPIC)  # pragma: no cover - liste d'intentions fermée

    # ------------------------------------------------------------------ contrôle 2 : identité
    def _handle_identity(self, slots: dict[SlotType, str], state: DialogueState) -> Decision:
        if state.is_locked:
            return Decision(DecisionKind.LOCKED)
        if state.is_verified:
            return Decision(DecisionKind.IDENTITY_VERIFIED, {"deja_verifie": True})
        self._collect_identity(slots, state)
        return self._review(state)

    def correct_identity(self, fields: list[str], state: DialogueState) -> Decision:
        """Le client dit que ces informations sont mal notées : elles seules sont oubliées, puis redemandées."""
        if state.is_locked:
            return Decision(DecisionKind.LOCKED)
        if state.is_verified:
            return Decision(DecisionKind.IDENTITY_VERIFIED, {"deja_verifie": True})
        state.identity_review = None
        for name in fields:
            state.identity_slots.pop(name, None)
        return self._review(state)

    @staticmethod
    def _collect_identity(slots: dict[SlotType, str], state: DialogueState) -> None:
        for s in _IDENTITY_SLOTS:
            if s in slots and state.identity_slots.get(s.value) != slots[s]:
                state.identity_slots[s.value] = slots[s]
                state.identity_review = None          # valeur changée : l'ancienne relecture ne vaut plus

    @staticmethod
    def _missing_identity(state: DialogueState) -> list[str]:
        return [s.value for s in _IDENTITY_SLOTS if s.value not in state.identity_slots]

    @classmethod
    def _identity_key(cls, ids: dict[str, str]) -> tuple[str, ...]:
        """Même identité à l'orthographe près : la confirmer deux fois ne compte qu'une fois."""
        return (ids[SlotType.NUMERO_COMMANDE.value], cls._name_key(ids[SlotType.NOM.value]),
                ids[SlotType.CODE_POSTAL.value])

    def _review(self, state: DialogueState) -> Decision:
        """Demande ce qui manque, sinon relit les 3 informations. Ne consulte jamais la base."""
        missing = self._missing_identity(state)
        if missing:
            return Decision(DecisionKind.ASK_IDENTITY, {"manquants": missing})
        key = self._identity_key(state.identity_slots)
        if key in state.refuted_identities:
            state.identity_review = None
            return self._failed(state, repeated=True)
        state.identity_review = key
        return Decision(DecisionKind.IDENTITY_CHECK, dict(state.identity_slots))

    @staticmethod
    def _failed(state: DialogueState, repeated: bool = False) -> Decision:
        return Decision(DecisionKind.IDENTITY_FAILED, {
            "essais_restants": MAX_VERIFICATION_FAILURES - state.verification_failures,
            **({"deja_refusee": True} if repeated else {})})

    def _verify_reviewed(self, state: DialogueState) -> Decision:
        """Compare à la base l'identité relue ET confirmée. Ne révèle jamais quel champ est faux."""
        reviewed, state.identity_review = state.identity_review, None
        if self._missing_identity(state) or self._identity_key(state.identity_slots) != reviewed:
            return self._review(state)                        # une valeur a changé depuis la relecture
        ids = state.identity_slots
        order_id = int(ids[SlotType.NUMERO_COMMANDE.value])
        if self.store.identity_locked(order_id):              # échecs d'appels précédents : raccrocher ne suffit pas
            state.locked_order, state.deferred_request = True, None
            return Decision(DecisionKind.LOCKED)
        order = self.store.get_order(order_id)
        customer = self.store.get_customer(order.customer_id) if order else None
        ok = (
            customer is not None
            and customer.postal_code == ids[SlotType.CODE_POSTAL.value]
            and self._name_matches(ids[SlotType.NOM.value], customer.first_name, customer.last_name)
        )
        if not ok:
            state.refuted_identities.append(reviewed)
            state.verification_failures += 1
            self.store.record_identity_failure(order_id)
            if state.is_locked:
                state.deferred_request, state.identity_slots = None, {}
                return Decision(DecisionKind.LOCKED)
            return self._failed(state)                        # les valeurs sont gardées : le client n'en corrige qu'une
        self.store.clear_identity_failures(order_id)
        state.identity_slots = {}
        state.verified_customer_id = customer.customer_id
        state.current_order_id = order.order_id
        deferred, state.deferred_request = state.deferred_request, None
        if deferred is None:
            return Decision(DecisionKind.IDENTITY_VERIFIED, {"prenom": customer.first_name}, identity_verified_now=True)
        # Le numéro a pu être corrigé depuis la demande : c'est le numéro confirmé qui compte.
        slots = {**normalize_slots(deferred), SlotType.NUMERO_COMMANDE: str(order.order_id)}
        follow = self._handle_order_request(deferred, slots, state)
        return Decision(follow.kind, follow.data, identity_verified_now=True)

    @staticmethod
    def _name_key(text: str) -> str:
        """Clé de comparaison tolérante aux variantes d'ORTHOGRAPHE produites par le STT :
        sans accents ni casse, sans espaces, sans « h », lettres doublées réduites
        (« Sarah Ben Ali » ≈ « Sara Benali »). Le numéro de commande et le code postal,
        eux, restent exigés à l'identique."""
        key = fold(text).replace(" ", "").replace("h", "")
        return re.sub(r"(.)\1+", r"\1", key)

    @classmethod
    def _name_matches(cls, given: str, first: str, last: str) -> bool:
        """Accepte « Prénom Nom », « Nom Prénom » ou le nom de famille seul."""
        g = cls._name_key(given)
        f, l = cls._name_key(first), cls._name_key(last)
        return bool(g) and g in {f + l, l + f, l}

    # ------------------------------------------------------------------ demandes sur commande
    def _handle_order_request(self, proposal: NLUResult, slots: dict[SlotType, str],
                              state: DialogueState) -> Decision:
        if state.is_locked:
            return Decision(DecisionKind.LOCKED)

        if not state.is_verified:
            # informations d'identité éventuellement données dans la même phrase
            self._collect_identity(slots, state)
            state.deferred_request = proposal
            return self._review(state)
        return self._order_decision(proposal.intent, slots, state)

    def _resolve_owned_order(self, slots: dict[SlotType, str], state: DialogueState) -> Order | Decision:
        if SlotType.NUMERO_COMMANDE in slots:
            order_id = int(slots[SlotType.NUMERO_COMMANDE])
        elif state.current_order_id is not None:
            order_id = state.current_order_id
        else:
            return Decision(DecisionKind.NEED_INFO, {"manquants": [SlotType.NUMERO_COMMANDE.value]})
        order = self.store.get_order(order_id)
        # Même réponse si la commande n'existe pas ou appartient à quelqu'un d'autre : rien n'est révélé.
        if order is None or order.customer_id != state.verified_customer_id:
            return Decision(DecisionKind.REFUSED, {"raison": "commande_introuvable", "order_id": order_id})
        state.current_order_id = order.order_id
        return order

    def _order_decision(self, intent: Intent, slots: dict[SlotType, str], state: DialogueState) -> Decision:
        order = self._resolve_owned_order(slots, state)
        if isinstance(order, Decision):
            return order

        if intent is Intent.STATUT_COMMANDE:
            return Decision(DecisionKind.ORDER_INFO, {"commande": order.to_public_dict()})

        if intent is Intent.CONFIRMER_COMMANDE:
            action = OrderAction(order.order_id, ActionType.CONFIRM)
        elif intent is Intent.ANNULER_COMMANDE:
            action = OrderAction(order.order_id, ActionType.CANCEL)
        else:
            # Contrôle 3 d'abord : sur une commande annulée, expédiée ou livrée, aucun détail n'est demandé
            possible = [a for a in MODIFICATIONS if a in available_actions(order.status)]
            wanted = _FIELD_ALIASES.get(fold(slots.get(SlotType.CHAMP, "")))
            if not possible or (wanted is not None and wanted not in possible):
                rule = check_transition(order.status, wanted or ActionType.MODIFY_ADDRESS)
                return Decision(DecisionKind.REFUSED, {
                    "raison": rule.reason, "alternative": rule.alternative,
                    "order_id": order.order_id, "statut": order.status.value,
                })
            built = self._build_modification(order, slots)
            if isinstance(built, Decision) and built.kind is DecisionKind.NEED_INFO and "champ" in built.data.get("manquants", ()):
                built.data["champs_possibles"] = [_FIELD_NAMES[a] for a in possible]
            if isinstance(built, Decision):
                return built
            action = built

        # Contrôle 3 : statut
        rule = check_transition(order.status, action.action_type)
        if not rule.allowed:
            return Decision(DecisionKind.REFUSED, {
                "raison": rule.reason, "alternative": rule.alternative,
                "order_id": order.order_id, "statut": order.status.value,
            })

        # Contrôle 5 : mise en attente + reformulation
        state.pending_action = PendingAction(action, state.verified_customer_id, state.turn_index)
        return Decision(DecisionKind.CONFIRMATION_REQUIRED, {
            "action": action.action_type.value,
            "order_id": order.order_id,
            "nouvelle_valeur": action.new_value,
            "article": self._item_label(order, action.item_no),
            "commande": order.to_public_dict(),
        })

    # ------------------------------------------------------------------ contrôle 4 : changement
    def _build_modification(self, order: Order, slots: dict[SlotType, str]) -> OrderAction | Decision:
        missing = [s.value for s in (SlotType.CHAMP, SlotType.NOUVELLE_VALEUR) if s not in slots]
        if missing:
            return Decision(DecisionKind.NEED_INFO, {"manquants": missing, "order_id": order.order_id})

        action_type = _FIELD_ALIASES.get(fold(slots[SlotType.CHAMP]))
        if action_type is None:
            return Decision(DecisionKind.REFUSED, {"raison": "champ_non_modifiable",
                                                   "champ": slots[SlotType.CHAMP]})
        value = slots[SlotType.NOUVELLE_VALEUR]

        if action_type is ActionType.MODIFY_ADDRESS:
            if not _ADDRESS_RE.match(value):
                return Decision(DecisionKind.NEED_INFO, {"manquants": ["adresse_complete"],
                                                         "raison": "adresse_incomplete"})
            if fold(value) == fold(order.delivery_address):
                return Decision(DecisionKind.REFUSED, {"raison": "valeur_identique"})
            return OrderAction(order.order_id, action_type, new_value=value)

        if action_type is ActionType.MODIFY_SLOT:
            key = _SLOT_ALIASES.get(fold(value)) or (value if value in DELIVERY_SLOTS else None)
            if key is None:
                return Decision(DecisionKind.NEED_INFO, {"manquants": ["creneau"], "raison": "creneau_inconnu",
                                                         "creneaux_possibles": list(DELIVERY_SLOTS)})
            if key == order.delivery_slot:
                return Decision(DecisionKind.REFUSED, {"raison": "valeur_identique"})
            return OrderAction(order.order_id, action_type, new_value=key)

        # quantité
        quantity = _parse_quantity(value)
        if quantity is None or not MIN_QUANTITY <= quantity <= MAX_QUANTITY:
            return Decision(DecisionKind.REFUSED, {"raison": "quantite_invalide",
                                                   "min": MIN_QUANTITY, "max": MAX_QUANTITY})
        item = self._find_item(order, slots.get(SlotType.ARTICLE))
        if item is None:
            return Decision(DecisionKind.NEED_INFO, {
                "manquants": [SlotType.ARTICLE.value],
                "articles": [i.product for i in order.items],
            })
        if item.quantity == quantity:
            return Decision(DecisionKind.REFUSED, {"raison": "valeur_identique"})
        return OrderAction(order.order_id, action_type, new_value=str(quantity), item_no=item.item_no)

    @staticmethod
    def _find_item(order: Order, article: str | None):
        if article is None:
            return order.items[0] if len(order.items) == 1 else None
        wanted = fold(article)
        matches = [i for i in order.items if wanted and (wanted in fold(i.product) or fold(i.product) in wanted)]
        return matches[0] if len(matches) == 1 else None

    @staticmethod
    def _item_label(order: Order, item_no: int | None) -> str | None:
        if item_no is None:
            return None
        return next((i.product for i in order.items if i.item_no == item_no), None)

    # ------------------------------------------------------------------ exécution
    def _execute_pending(self, state: DialogueState, model_name: str) -> Decision:
        pending = state.pending_action
        state.pending_action = None
        # Tout est revérifié au moment d'écrire : identité, propriété, statut (il a pu changer).
        if state.verified_customer_id != pending.customer_id or state.is_locked:
            return Decision(DecisionKind.REFUSED, {"raison": "identite_non_valide"})
        order = self.store.get_order(pending.action.order_id)
        if order is None or order.customer_id != pending.customer_id:
            return Decision(DecisionKind.REFUSED, {"raison": "commande_introuvable"})
        rule = check_transition(order.status, pending.action.action_type)
        if not rule.allowed:
            return Decision(DecisionKind.REFUSED, {"raison": rule.reason, "alternative": rule.alternative,
                                                   "order_id": order.order_id})

        approval = Approval(
            action=pending.action,
            customer_id=pending.customer_id,
            checks=REQUIRED_CHECKS,
            session_id=state.session_id,
            turn=state.turn_index,
            model_name=model_name,
        )
        before = order.to_public_dict()
        try:
            after = self.store.apply(pending.action, approval)
        except ConcurrentChangeError:
            # Un autre appel a modifié la commande entre-temps : on relit l'état réel et on le dit, sans rien écrire.
            now = self.store.get_order(order.order_id)
            rule = check_transition(now.status, pending.action.action_type)
            return Decision(DecisionKind.REFUSED, {"raison": rule.reason or "commande_modifiee", "alternative": rule.alternative,
                                                   "order_id": order.order_id})
        return Decision(DecisionKind.EXECUTED, {
            "action": pending.action.action_type.value,
            "order_id": order.order_id,
            "avant": before,
            "apres": after.to_public_dict(),
        })
