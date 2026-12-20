"""Réponses construites à partir de la décision, de la commande réelle et de la conversation.

Règle unique : chaque fait dit au client (numéro, montant, statut, règle, horaire) vient de la décision de la politique,
de la commande lue en base ou de la FAQ. Le composeur choisit quoi dire et comment, jamais ce qui est vrai.
Chaque réponse annonce aussi la question qu'elle pose : c'est elle que le prochain « oui » confirmera.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from agent.understanding import ACTION_INTENTS, AgentDecision as A, Memory, proposal_of
from voice_secretary.dialogue.policy import Decision, DecisionKind as K
from voice_secretary.dialogue.state import DialogueState
from voice_secretary.dialogue.templates import CONTACT_QUESTION, GREETING, STATUS_LABELS, WELCOME, euros
from voice_secretary.nlu.base import Intent as I, NLUResult, SlotType as S
from voice_secretary.opening_hours import ADVISORS, ASSISTANT, advisors_now
from voice_secretary.orders.actions import ActionType, OrderAction
from voice_secretary.orders.faq import FAQ
from voice_secretary.orders.models import DELIVERY_SLOTS, MAX_QUANTITY, MIN_QUANTITY, Order
from voice_secretary.orders.rules import check_transition
from voice_secretary.orders.store import OrderStore
from voice_secretary.text.normalize import fold

MONTHS = ("janvier février mars avril mai juin juillet août septembre octobre novembre décembre").split()
IDENTITY = {"numero_commande": "le numéro de commande", "nom": "votre nom", "code_postal": "votre code postal"}
KEYBOARD = "Vous pouvez écrire votre réponse avec le bouton clavier."
#: façons de redemander une information mal transcrite, de la plus simple à la plus sûre
ASK_AGAIN = {
    "numero_commande": ("Quel est le numéro de commande ?",
                        "Dites le numéro de commande chiffre par chiffre, par exemple : un, zéro, quatre, deux."),
    "nom": ("Quel est votre nom ?",
            "Épelez votre nom de famille, lettre par lettre."),
    "code_postal": ("Quel est votre code postal ? Dites-le chiffre par chiffre.",
                    "Dites les cinq chiffres du code postal un par un, en marquant une petite pause entre chacun."),
}


@dataclass
class Reply:
    text: str
    question: str | None = None                 # confirm, offer, identity, identity_check, info, else
    expected: list[str] = field(default_factory=list)
    offer: NLUResult | None = None


# ---------------------------------------------------------------------- mots
def join(parts: list[str], last: str = "et") -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + f" {last} " + parts[-1]


def product(name: str) -> str:
    return name if name[:2].isupper() else name[0].lower() + name[1:]


def items_text(order: dict) -> str:
    return join([product(i["product"]) + (f" en {i['quantity']} exemplaires" if i["quantity"] > 1 else "")
                 for i in order["items"]])


def date_text(iso: str) -> str:
    y, m, d = (int(x) for x in iso[:10].split("-"))
    return f"{'1er' if d == 1 else d} {MONTHS[m - 1]} {y}"


def action_noun(action: OrderAction) -> str:
    return {ActionType.CANCEL: "l'annulation", ActionType.CONFIRM: "la confirmation",
            ActionType.MODIFY_ADDRESS: "le changement d'adresse", ActionType.MODIFY_SLOT: "le changement de créneau",
            ActionType.MODIFY_QUANTITY: "le changement de quantité"}[action.action_type] + f" de la commande {action.order_id}"


def request_verb(request: NLUResult, with_number: bool = True) -> str:
    """« annuler la commande 1042 », « modifier l'adresse de livraison »…"""
    number = request.slots.get(S.NUMERO_COMMANDE)
    target = f"la commande {number}" if number and with_number else "votre commande"
    if request.intent is I.ANNULER_COMMANDE:
        return f"annuler {target}"
    if request.intent is I.CONFIRMER_COMMANDE:
        return f"confirmer {target}"
    if request.intent is I.MODIFIER_COMMANDE:
        champ = fold(request.slots.get(S.CHAMP, ""))
        what = {"adresse": "l'adresse de livraison", "creneau": "le créneau de livraison", "quantite": "la quantité"}.get(champ)
        return f"modifier {what} de {target}" if what else f"modifier {target}"
    return f"consulter {target}"


class Composer:
    def __init__(self, store: OrderStore, faq: FAQ, session_id: str = "",
                 clock: Callable[[], datetime] = datetime.now) -> None:
        self.store, self.faq, self.session_id, self.clock = store, faq, session_id, clock

    def _advisors(self) -> str:
        return advisors_now(self.clock())

    def _pick(self, memory: Memory, key: str, *options: str) -> str:
        """Formulation suivante pour cette situation : la même phrase ne revient pas deux fois de suite."""
        n = memory.used[key]
        memory.used[key] += 1
        return options[n % len(options)]

    def _fact(self, entry_id: str) -> str:
        return next(e.answer for e in self.faq.entries if e.entry_id == entry_id)

    def _article(self, action: OrderAction) -> str | None:
        order = self.store.get_order(action.order_id)
        return next((i.product for i in order.items if i.item_no == action.item_no), None) if order else None

    # ------------------------------------------------------------------ point d'entrée
    def welcome(self) -> Reply:
        """Accueil de Filindra : la question finale attend la réponse de la personne appelée."""
        return Reply(GREETING, "contact")

    def compose(self, d: Decision, text: str, state: DialogueState, memory: Memory, order: Order | None,
                focus: str | None = None, offer: NLUResult | None = None, abandoned: OrderAction | None = None) -> Reply:
        body = self._info(d, state, memory, order, offer) if d.kind is A.INFO else \
            self._clarify(d, state, memory, offer) if d.kind is A.CLARIFY else \
            self._decision(d, text, state, memory, order, focus)

        if memory.voice and body.question == "identity":     # conseils utiles au micro seulement, avant la question
            head, dot, question = body.text.rpartition(". ")
            tips = "Dites le code postal chiffre par chiffre. " \
                if "code_postal" in body.expected and "chiffre" not in body.text and d.kind is not K.IDENTITY_FAILED else ""
            if d.kind in (K.IDENTITY_FAILED, K.ASK_REPHRASE, A.CLARIFY) and "clavier" not in body.text:
                tips += "Vous pouvez aussi répondre avec le bouton clavier. "
            body.text = f"{head}{dot}{tips}{question}"

        prefix = []
        if d.identity_verified_now and d.kind is not K.IDENTITY_VERIFIED:
            customer = self.store.get_customer(state.verified_customer_id)
            prefix.append(f"Merci {customer.first_name}, votre identité est vérifiée.")
        if abandoned is not None and d.kind is not K.ACTION_ABANDONED:
            if d.kind is K.CONFIRMATION_REQUIRED and state.pending_action and state.pending_action.action == abandoned:
                prefix.append("C'est bien noté.")                   # même demande, redite : rien n'est remplacé
            elif d.kind is K.CONFIRMATION_REQUIRED:
                prefix.append("D'accord, je remplace la demande précédente.")
            elif d.kind is K.GOODBYE:
                prefix.append(f"Je n'ai pas effectué {action_noun(abandoned)}.")
            elif body.question in (None, "else") and not (order and not check_transition(order.status, abandoned.action_type).allowed):
                request = proposal_of(abandoned, self._article(abandoned))
                body = Reply(f"{self._without_closing(body)} Je n'ai pas effectué {action_noun(abandoned)}. "
                             f"Souhaitez-vous toujours {request_verb(request)} ?", "offer", offer=request)
        body.text = re.sub(r"\s+", " ", " ".join([*prefix, body.text])).strip()
        return body

    @staticmethod
    def _without_closing(reply: Reply) -> str:
        """Réponse sans sa question d'ouverture finale : une seule question est posée à la fois."""
        head, _, tail = reply.text.rpartition(". ")
        return head + "." if head and tail.endswith("?") else reply.text

    # ------------------------------------------------------------------ questions
    def confirm_question(self, action: OrderAction) -> str:
        n = action.order_id
        if action.action_type is ActionType.CANCEL:
            return f"Confirmez-vous l'annulation de la commande {n} ?"
        if action.action_type is ActionType.CONFIRM:
            return f"Voulez-vous que je confirme la commande {n} ?"
        if action.action_type is ActionType.MODIFY_ADDRESS:
            return f"Confirmez-vous cette nouvelle adresse pour la commande {n} : {action.new_value} ?"
        if action.action_type is ActionType.MODIFY_SLOT:
            return f"Confirmez-vous la livraison de la commande {n} {DELIVERY_SLOTS[action.new_value]} ?"
        return (f"Confirmez-vous une quantité de {action.new_value} pour l'article {product(self._article(action) or '')} "
                f"de la commande {n} ?")

    def _need_question(self, memory: Memory, need: dict[str, Any]) -> str:
        fields, partial = need["manquants"], memory.partial
        if "numero_commande" in fields:
            return "De quelle commande s'agit-il ?"
        if "article" in fields and len(need["articles"]) == 1:
            return f"Cette commande ne contient que cet article : {product(need['articles'][0])}. Est-ce bien celui-là ?"
        if "article" in fields:
            return f"Pour quel article : {join([product(a) for a in need['articles']], 'ou')} ?"
        if "creneau" in fields:
            return "Préférez-vous le matin, l'après-midi ou la soirée ?"
        if "adresse_complete" in fields:
            return ("Il me faut l'adresse complète : le numéro, la rue, le code postal et la ville. Quelle est-elle ?"
                    if need.get("raison") and not partial.get(S.NOUVELLE_VALEUR) else
                    f"J'ai noté « {partial.get(S.NOUVELLE_VALEUR, '')} », mais il manque une partie de l'adresse. "
                    "Pouvez-vous me donner le code postal et la ville ?")
        if "champ" in fields:
            names = {"adresse": "l'adresse", "creneau": "le créneau de livraison", "quantite": "la quantité"}
            possible = [names[c] for c in need.get("champs_possibles") or names]       # seulement ce que le statut permet
            return f"Que voulez-vous modifier : {join(possible, 'ou')} ?"
        champ = fold(partial.get(S.CHAMP, ""))
        return {"adresse": "Quelle est la nouvelle adresse, avec le code postal et la ville ?",
                "creneau": "Quel créneau préférez-vous : le matin, l'après-midi ou la soirée ?",
                "quantite": "Quelle quantité souhaitez-vous ?"}.get(champ, "Quelle est la nouvelle valeur ?")

    @staticmethod
    def _identity_check(state: DialogueState) -> Reply:
        """Relecture : ce qui est noté, jamais si c'est juste. La comparaison n'a lieu qu'après le « oui »."""
        ids = state.identity_slots
        return Reply(f"J'ai noté la commande {ids['numero_commande']}, au nom de {ids['nom']}, "
                     f"code postal {' '.join(ids['code_postal'])}. Est-ce exact ?", "identity_check", list(IDENTITY))

    @staticmethod
    def _which_field() -> Reply:
        return Reply("Quelle information dois-je corriger : le numéro de commande, le nom ou le code postal ?",
                     "identity", list(IDENTITY))

    def _missing(self, state: DialogueState) -> list[str]:
        return [f for f in IDENTITY if f not in state.identity_slots]

    def resume(self, state: DialogueState, memory: Memory, closing: bool = True) -> Reply:
        """Ce qui était en cours avant la question du client, sinon une ouverture."""
        if state.pending_action is not None:
            return Reply(self.confirm_question(state.pending_action.action), "confirm")
        if memory.contact is None and state.deferred_request is None and not state.is_verified and not state.identity_slots:
            return Reply(CONTACT_QUESTION, "contact")
        if not state.is_verified and not state.is_locked and len(state.identity_slots) == len(IDENTITY):
            return self._identity_check(state) if state.identity_review is not None else self._which_field()
        if state.deferred_request is not None and not state.is_verified and not state.is_locked:
            missing = self._missing(state)
            # numéro à redonner : ne pas le citer en le demandant
            goal = request_verb(state.deferred_request, with_number="numero_commande" not in missing)
            return Reply(f"Pour {goal}, il me manque encore "
                         f"{join([IDENTITY[f] for f in missing])}. Pouvez-vous me le{'s' if len(missing) > 1 else ''} donner ?",
                         "identity", missing)
        if memory.partial and memory.need:
            return Reply(self._need_question(memory, memory.need), "info", list(memory.need["manquants"]))
        if not closing:
            return Reply("", "else")
        return Reply(self._pick(memory, "else", "Puis-je faire autre chose pour vous ?", "Avez-vous une autre question ?",
                                "Que puis-je faire d'autre ?", "Voulez-vous savoir autre chose ?"), "else")

    def _then(self, text: str, state: DialogueState, memory: Memory) -> Reply:
        after = self.resume(state, memory)
        after.text = f"{text} {after.text}".strip()
        return after

    # ------------------------------------------------------------------ décisions de la politique
    def _decision(self, d: Decision, text: str, state: DialogueState, memory: Memory, order: Order | None,
                  focus: str | None) -> Reply:
        k, data = d.kind, d.data
        if k is K.GREETING:
            if state.deferred_request or memory.partial:
                return self._then("Bonjour !", state, memory)
            return Reply(self._pick(memory, "salut", "Bonjour ! Que puis-je faire pour vous ?",
                                    "Oui, je vous écoute. Que puis-je faire pour vous ?"), "else")
        if k is K.GOODBYE:
            done = self._done(state)
            return Reply((f"Pour récapituler, {done}. " if done else "") + "Merci de votre appel, au revoir et bonne journée !")
        if k is K.OFF_TOPIC:
            return self._then(self._pick(
                memory, "hors_sujet",
                "Je ne peux pas vous aider sur ce sujet : je m'occupe des commandes et des questions sur la boutique.",
                "Cela sort de ce que je sais faire. Je peux vous parler de vos commandes, de la livraison ou des retours."),
                state, memory)
        if k is K.FAQ_ANSWER:
            return self._then(self._faq_text(data, text, order), state, memory)
        if k is K.FAQ_UNKNOWN:
            return self._then("Je n'ai pas cette information et je préfère ne pas vous répondre au hasard. "
                              + self._advisors(), state, memory)
        if k is K.ASK_REPHRASE:
            slot = data.get("slot")
            if slot in IDENTITY and memory.tries[slot] >= 2:
                return self._ask_again(slot, memory)
            if slot in IDENTITY:
                detail = " : il comporte cinq chiffres" if slot == "code_postal" else ""
                return Reply(f"Je n'ai pas bien compris {IDENTITY[slot]}{detail}. Pouvez-vous le répéter lentement ?",
                             "identity", [slot])
            return self._not_understood(state, memory)
        if k is K.ASK_IDENTITY:
            return self._ask_identity(data["manquants"], state, memory)
        if k is K.IDENTITY_FAILED:
            n = data["essais_restants"]
            after = self._which_field()
            first = "Ce sont les mêmes informations que tout à l'heure, elles ne correspondent toujours pas. " \
                if data.get("deja_refusee") else "Ces trois informations ne correspondent pas ensemble. "
            after.text = (f"{first}Il vous reste {n} essai{'s' if n > 1 else ''}. Je garde ce que vous m'avez donné. {after.text}")
            return after
        if k is K.IDENTITY_CHECK:
            return self._identity_check(state)
        if k is K.IDENTITY_CORRECTION:
            after = self._which_field()
            after.text = f"D'accord. {after.text}"
            return after
        if k is K.IDENTITY_VERIFIED:
            if data.get("deja_verifie"):
                return Reply("Votre identité est déjà vérifiée. Que souhaitez-vous faire ?", "else")
            return Reply(f"Merci {data['prenom']}, votre identité est vérifiée. "
                         f"Que souhaitez-vous faire pour la commande {state.current_order_id} ?", "else")
        if k is K.LOCKED:
            return Reply(("Pour votre sécurité, l'accès à cette commande est suspendu pour quelques dizaines de minutes. "
                          if state.locked_order else
                          "Pour votre sécurité, je ne peux plus accéder aux commandes pendant cet appel. ")
                         + self._advisors() + " Je peux encore répondre à vos questions générales.", "else")
        if k is K.NEED_INFO:
            return Reply(self._need_question(memory, data), "info", list(data["manquants"]))
        if k is K.ORDER_INFO:
            return self._then(self._order_text(data["commande"], focus, state, memory), state, memory)
        if k is K.REFUSED:
            return self._refusal(data, state, memory, order)
        if k is K.CONFIRMATION_REQUIRED:
            return Reply(self._confirmation_text(data, state, memory), "confirm")
        if k is K.EXECUTED:
            return self._then(self._executed_text(data), state, memory)
        if k is K.ACTION_ABANDONED:
            return self._then("Très bien, je ne change rien" + (f" : la commande {order.order_id} reste "
                                                              f"{STATUS_LABELS[order.status.value]}." if order else "."), state, memory)
        if k is K.NOTHING_PENDING:
            if state.deferred_request is not None or memory.partial:
                return self._then("D'accord.", state, memory)
            return Reply("D'accord. Que puis-je faire pour vous ?" if not state.is_verified else
                         "D'accord. Aucune action n'est en attente. Que souhaitez-vous faire ?", "else")
        raise ValueError(k)

    def _ask_again(self, field: str, memory: Memory) -> Reply:
        """Information déjà demandée et mal comprise : on change de méthode au lieu de répéter la même question."""
        n = memory.tries[field]
        text = ASK_AGAIN[field][min(max(n - 1, 0), 1)]
        if n >= 3:
            text = f"Je n'arrive pas à bien noter {IDENTITY[field]}. {KEYBOARD} " + \
                ((self._advisors() + " ") if n == 4 else "") + ASK_AGAIN[field][1]
        return Reply(text, "identity", [field])

    def _ask_identity(self, missing: list[str], state: DialogueState, memory: Memory) -> Reply:
        if len(missing) == 1 and memory.tries[missing[0]]:
            return self._ask_again(missing[0], memory)
        wanted = join([IDENTITY[f] for f in missing])
        them = "les" if len(missing) > 1 else "le"
        got = [f for f in IDENTITY if f not in missing]
        if memory.question == "identity" and got:
            number = state.identity_slots.get("numero_commande")
            noted = f"Merci, j'ai noté la commande {number}." if memory.expected and "numero_commande" in memory.expected and number \
                else "Merci."
            return Reply(f"{noted} Il me manque encore {wanted}. Pouvez-vous me {them} donner ?", "identity", missing)
        goal = request_verb(state.deferred_request) if state.deferred_request is not None else "accéder à votre commande"
        return Reply(self._pick(memory, "identite",
                                f"Pour {goal}, je dois d'abord vérifier votre identité. Pouvez-vous me donner {wanted} ?",
                                f"Je peux {goal}, mais il me faut encore {wanted}. Pouvez-vous me {them} donner ?"),
                     "identity", missing)

    def _faq_text(self, data: dict, text: str, order: Order | None) -> str:
        """Réponse de la FAQ, complétée par la situation réelle de la commande ; plusieurs sujets si le client en pose."""
        ids = [data["faq_id"]]
        parts = [p for p in re.split(r"[?;]| et (?=quel|comment|combien|est|quand|puis|les |la |le )", text) if p.strip()]
        for part in parts if len(parts) > 1 else []:
            entry = self.faq.answer(part)
            if entry and entry.entry_id not in ids and len(ids) < 2:
                ids.append(entry.entry_id)
        out = []
        for entry_id in ids:
            out.append(self._fact(entry_id))
            action = {"annulation_conditions": ActionType.CANCEL, "modification_conditions": ActionType.MODIFY_SLOT}.get(entry_id)
            if order and action:
                allowed = check_transition(order.status, action).allowed
                verb = "annulée" if action is ActionType.CANCEL else "modifiée"
                status = STATUS_LABELS[order.status.value]
                out.append(f"La commande {order.order_id} est {status} : elle "
                           + (f"peut donc encore être {verb}." if allowed else f"ne peut plus être {verb}."))
        return " ".join(out)

    # ------------------------------------------------------------------ commande
    def _order_text(self, o: dict, focus: str | None, state: DialogueState, memory: Memory) -> str:
        n, status, slot = o["order_id"], o["status"], DELIVERY_SLOTS[o["delivery_slot"]]
        open_order = status in ("en_attente", "confirmee", "expediee")
        when = f"La livraison est prévue {slot}" if open_order else ""
        known, memory.known_order = memory.known_order == n, n
        if focus == "prix":
            units = [f"{product(i['product'])} à {euros(i['unit_price_cents'])}" + (f", en {i['quantity']} exemplaires"
                     if i["quantity"] > 1 else "") for i in o["items"]]
            detail = f" : {join(units)}" if len(units) > 1 or o["items"][0]["quantity"] > 1 else ""
            return f"Le montant de la commande {n} est de {euros(o['total_cents'])}{detail}."
        if focus == "articles":
            return f"La commande {n} contient : {items_text(o)}."
        if focus == "adresse":
            return f"La commande {n} {'doit être' if open_order else 'devait être'} livrée à cette adresse : {o['delivery_address']}."
        if focus == "date":
            return f"La commande {n} a été passée le {date_text(o['created_at'])}."
        if focus == "creneau":
            if not open_order:
                return f"La commande {n} est {STATUS_LABELS[status]}, aucune livraison n'est donc prévue."
            return (f"{when}. Je n'ai pas la date exacte. " + self._fact("delais_livraison"))
        if focus in ("possible_annuler", "possible_modifier"):
            return self._possible(n, focus)
        if focus == "autres":
            ids = self.store.orders_of_customer(state.verified_customer_id)
            lines = [f"la {i}, {STATUS_LABELS[self.store.get_order(i).status.value]}" for i in ids]
            return ("Je ne vois pas d'autre commande à votre nom." if len(ids) == 1 else
                    f"Vous avez {len(ids)} commandes : {join(lines)}.")
        if known or focus == "statut":
            extra = {"expediee": " " + self._fact("suivi").split(". ")[0] + ".", "annulee": "", "livree": ""}.get(status)
            return f"La commande {n} est {STATUS_LABELS[status]}." + (f" {when}." if extra is None else extra)
        return (f"La commande {n} est {STATUS_LABELS[status]} : {items_text(o)}, pour {euros(o['total_cents'])}."
                + (f" {when}, au {o['delivery_address']}." if open_order else ""))

    def _possible(self, order_id: int, focus: str) -> str:
        order = self.store.get_order(order_id)
        status = STATUS_LABELS[order.status.value]
        if focus == "possible_annuler":
            rule = check_transition(order.status, ActionType.CANCEL)
            return (f"Oui, la commande {order_id} est {status}, elle peut encore être annulée." if rule.allowed else
                    f"Non, la commande {order_id} est {status}. " + self._fact("annulation_conditions"))
        names = {ActionType.MODIFY_ADDRESS: "l'adresse", ActionType.MODIFY_SLOT: "le créneau", ActionType.MODIFY_QUANTITY: "la quantité"}
        can = [label for action, label in names.items() if check_transition(order.status, action).allowed]
        return (f"Oui, la commande {order_id} est {status} : vous pouvez modifier {join(can)}." if can else
                f"Non, la commande {order_id} est {status}. " + self._fact("modification_conditions"))

    def _confirmation_text(self, data: dict, state: DialogueState, memory: Memory) -> str:
        o, action = data["commande"], state.pending_action.action
        known, memory.known_order = memory.known_order == o["order_id"], o["order_id"]
        question = self.confirm_question(action)
        if action.action_type in (ActionType.CANCEL, ActionType.CONFIRM) and not known:
            return f"La commande {o['order_id']} contient : {items_text(o)}, pour {euros(o['total_cents'])}. {question}"
        if action.action_type is ActionType.MODIFY_SLOT:
            return f"Elle est actuellement prévue {DELIVERY_SLOTS[o['delivery_slot']].split(',')[0]}. {question}"
        if action.action_type is ActionType.MODIFY_QUANTITY:
            item = next(i for i in o["items"] if i["item_no"] == action.item_no)
            total = o["total_cents"] + (int(action.new_value) - item["quantity"]) * item["unit_price_cents"]
            return f"Le total passerait de {euros(o['total_cents'])} à {euros(total)}. {question}"
        return question

    def _executed_text(self, data: dict) -> str:
        n, after, action = data["order_id"], data["apres"], ActionType(data["action"])
        if action is ActionType.CANCEL:
            return f"C'est fait, la commande {n} est annulée. {self._fact('remboursement')}"
        if action is ActionType.CONFIRM:
            return f"C'est fait, la commande {n} est confirmée. La livraison est prévue {DELIVERY_SLOTS[after['delivery_slot']]}."
        if action is ActionType.MODIFY_ADDRESS:
            return f"C'est fait, la commande {n} sera livrée au {after['delivery_address']}."
        if action is ActionType.MODIFY_SLOT:
            return f"C'est fait, la commande {n} sera livrée {DELIVERY_SLOTS[after['delivery_slot']]}."
        return f"C'est fait. La commande {n} contient maintenant : {items_text(after)}, pour {euros(after['total_cents'])}."

    def _refusal(self, data: dict, state: DialogueState, memory: Memory, order: Order | None) -> Reply:
        reason, n = data.get("raison", ""), data.get("order_id") or (order.order_id if order else None)
        if reason == "commande_introuvable":
            return Reply(f"Je ne trouve pas de commande {n} parmi les vôtres. Pouvez-vous vérifier le numéro ?", "else")
        if reason == "quantite_invalide":
            return Reply(f"La quantité doit être comprise entre {MIN_QUANTITY} et {MAX_QUANTITY}. Quelle quantité souhaitez-vous ?",
                         "info", ["nouvelle_valeur"])
        text = {
            "deja_confirmee": f"La commande {n} est déjà confirmée, il n'y a rien à faire.",
            "deja_expediee": f"La commande {n} est déjà expédiée : elle ne peut plus être ni modifiée ni annulée.",
            "deja_livree": f"La commande {n} a déjà été livrée.",
            "deja_annulee": f"La commande {n} est déjà annulée.",
            "commande_annulee": f"La commande {n} est annulée, elle ne peut plus être modifiée ni confirmée.",
            "quantite_apres_confirmation": f"La commande {n} est confirmée, sa quantité ne peut plus changer.",
            "champ_non_modifiable": "Je peux seulement modifier l'adresse, le créneau de livraison ou la quantité.",
            "valeur_identique": "C'est déjà ce qui est enregistré, il n'y a rien à changer.",
            "identite_non_valide": "Votre identité n'est plus valide, je ne peux pas effectuer cette action.",
            "commande_modifiee": f"La commande {n} vient d'être modifiée par ailleurs : je n'ai rien changé.",
        }.get(reason, "Je ne peux pas effectuer cette action.")
        if data.get("alternative") in ("retour", "retour_30_jours"):
            text += " " + self._fact("retours")
        if data.get("alternative") == "annuler_puis_recommander":
            text += " Vous pouvez en revanche l'annuler, puis en passer une nouvelle."
        return self._then(text, state, memory)

    # ------------------------------------------------------------------ conversation
    def _not_understood(self, state: DialogueState, memory: Memory) -> Reply:
        if memory.misses >= 4 and state.pending_action is None:
            return self._then(f"Je n'arrive toujours pas à vous comprendre. {KEYBOARD} {self._advisors()}", state, memory)
        if memory.misses == 3 and state.pending_action is None:
            return self._then(f"Je n'arrive pas à vous comprendre. {KEYBOARD}", state, memory)
        if memory.misses == 2 and state.pending_action is None:
            return self._then("Je n'arrive pas à comprendre. Essayez une phrase courte, par exemple : où en est ma commande, "
                              "ou je veux annuler ma commande.", state, memory)
        sorry = self._pick(memory, "pardon", "Excusez-moi, je n'ai pas bien compris.", "Pardon, je n'ai pas saisi.",
                           "Je ne suis pas sûre d'avoir compris.")
        after = self.resume(state, memory, closing=False)
        if not after.text:
            after.text = "Pouvez-vous le dire autrement ?"
        after.text = f"{sorry} {after.text}"
        return after

    def _clarify(self, d: Decision, state: DialogueState, memory: Memory, offer: NLUResult | None) -> Reply:
        reason, data = d.data["raison"], d.data
        if reason == "intention_incertaine" and offer is not None:
            return Reply(self._pick(memory, "offre", f"Je veux être sûre de bien comprendre. Souhaitez-vous {request_verb(offer)} ?",
                                    f"Vous souhaitez {request_verb(offer)}, c'est bien cela ?"), "offer", offer=offer)
        if reason == "changement_intention" and offer is not None:
            before = request_verb(NLUResult(I(data["avant"]), {}))
            return Reply(f"Vous m'avez demandé d'{before} ; souhaitez-vous plutôt {request_verb(offer)} ?"
                         if before[0] in "aeiou" else f"Vous m'avez demandé de {before} ; souhaitez-vous plutôt {request_verb(offer)} ?",
                         "offer", offer=offer)
        if reason == "contact_autre_personne":
            return Reply("Je comprends. Je ne peux donner aucune information sur cette commande qu'à la personne qui l'a "
                         "passée. Pouvez-vous lui passer le téléphone ?", "contact")
        if reason == "contact_indisponible":
            return Reply("Je comprends. Je ne peux pas programmer de rappel. La personne qui a passé la commande peut nous "
                         f"recontacter quand elle le souhaite : {ASSISTANT[0].lower() + ASSISTANT[1:]} {ADVISORS} "
                         "Merci et bonne journée !", "else")
        if reason == "contact_a_preciser":
            return Reply(f"Pour continuer, j'ai besoin d'une réponse claire. {CONTACT_QUESTION} Répondez par oui ou par non.",
                         "contact")
        if reason == "demande_gardee":
            return self._then(f"D'accord, je garde votre demande : {request_verb(NLUResult(I(data['intention']), {}))}.", state, memory)
        if reason == "question_non_entendue":
            return self._then("Vous avez répondu avant la fin de ma question, je la repose.", state, memory)
        if reason == "remerciement":
            return self._then("Avec plaisir.", state, memory)
        if reason == "apres_identite":
            return self._then("Je pourrai vous donner ce détail dès que votre identité sera vérifiée.", state, memory)
        if reason == "confirmation_incertaine":
            after = self.resume(state, memory)
            after.text = f"J'ai besoin d'une réponse claire avant d'agir. {after.text} Répondez par oui ou par non."
            return after
        if reason == "audio":
            after = self.resume(state, memory, closing=False)
            n = memory.misses
            heard = ("Je ne vous ai pas bien entendu." if n <= 1 else
                     "Le son n'est pas assez clair. Parlez plus près du micro, avec une phrase courte." if n == 2 else
                     f"Je n'arrive toujours pas à vous entendre. {KEYBOARD}" if n == 3 else
                     f"Votre micro ne semble pas bien fonctionner, je le mets en pause. {KEYBOARD} {self._advisors()}")
            after.text = f"{heard} {after.text or ('Pouvez-vous répéter ?' if n <= 2 else 'Que voulez-vous faire ?')}"
            return after
        if reason == "identite_a_preciser":
            return self._which_field()
        if reason == "nombre_illisible":
            fields = [f for f in data.get("attendu") or [] if f in IDENTITY and f != "nom"] or ["numero_commande"]
            if len(fields) == 1 and memory.tries[fields[0]] >= 2:
                return self._ask_again(fields[0], memory)
            return Reply(f"Je n'ai pas bien saisi {join([IDENTITY[f] for f in fields])}. Pouvez-vous le dire chiffre par chiffre ?",
                         "identity", list(data.get("attendu") or fields))
        if reason == "plusieurs_commandes":
            return Reply(f"J'ai entendu plusieurs numéros : {join(data['numeros'])}. Lequel est le bon ?", "identity"
                         if not state.is_verified else "else", ["numero_commande"])
        if reason == "plusieurs_actions":
            verbs = [request_verb(NLUResult(I(a), {})) for a in data["actions"]]
            return Reply(f"Je traite une demande à la fois. Voulez-vous {join(verbs, 'ou')} ?", "else")
        if reason == "action_niee":
            verb = request_verb(NLUResult(I(data["action"]), {})) if I(data["action"]) in ACTION_INTENTS else "modifier"
            return self._then(f"C'est noté, je ne vais pas {verb}.", state, memory)
        text = {
            "proposition_refusee": "D'accord, je n'ai rien changé.",
            "demande_abandonnee": "D'accord, je laisse cette demande de côté, rien n'a été modifié.",
            "je_vous_ecoute": "Je vous écoute.",
            "une_commande_a_la_fois": "Je ne peux traiter qu'une commande à la fois. Laquelle voulez-vous commencer par traiter ?",
            "jour_non_modifiable": "Je ne peux pas choisir le jour de livraison, seulement le créneau. "
                                   "Préférez-vous le matin, l'après-midi ou la soirée ?",
            "une_modification_a_la_fois": "Je fais un changement à la fois. Voulez-vous commencer par l'adresse ou par le créneau ?",
            "plusieurs_creneaux": "J'ai entendu plusieurs créneaux. Préférez-vous le matin, l'après-midi ou la soirée ?",
        }.get(reason)
        if text is None:
            return self._not_understood(state, memory)
        if reason in ("jour_non_modifiable", "plusieurs_creneaux"):
            return Reply(text, "info", ["creneau"])
        if text.endswith("?"):
            return Reply(text, "else")
        return Reply(f"{text} Que souhaitez-vous faire ?" if reason != "je_vous_ecoute" else f"{text} Que voulez-vous savoir ?", "else")

    def _done(self, state: DialogueState) -> str:
        verbs = {"confirmer": "j'ai confirmé la commande {}", "annuler": "j'ai annulé la commande {}",
                 "modifier_adresse": "j'ai changé l'adresse de la commande {}",
                 "modifier_creneau": "j'ai changé le créneau de la commande {}",
                 "modifier_quantite": "j'ai changé la quantité de la commande {}"}
        done = [verbs[e["action"]].format(e["order_id"]) for e in self.store.audit_entries(self.session_id)]
        return join(done) if done else ""

    def silence(self, state: DialogueState, memory: Memory) -> Reply:
        """Relance d'un client silencieux ; la question en cours est reposée, donc un « oui » y répond bien."""
        n, after = memory.silences, self.resume(state, memory, closing=False)
        if n <= 1:
            after.text = f"Êtes-vous toujours là ? {after.text or 'Que puis-je faire pour vous ?'}"
        elif n == 2:
            after.text = f"Je ne vous entends pas. {KEYBOARD} Vous pouvez aussi dire au revoir pour terminer. {after.text}".strip()
        else:
            after.text = ("Je mets le micro en pause et je reste disponible. Réactivez le micro ou écrivez quand vous voulez "
                          "reprendre, ou terminez l'appel.")
        return after

    def _info(self, d: Decision, state: DialogueState, memory: Memory, order: Order | None,
              offer: NLUResult | None = None) -> Reply:
        topic = d.data["sujet"]
        if topic == "repeter":
            previous = memory.last_reply
            return Reply(previous if previous.startswith("Je répète") else f"Je répète. {previous}", memory.question,
                         memory.expected, memory.offer)
        if topic == "recapitulatif":
            done = self._done(state)
            return self._then(f"Depuis le début de l'appel, {done}." if done else
                              "Je n'ai rien modifié depuis le début de l'appel.", state, memory)
        if topic == "aide":
            return self._then("Je peux vous dire où en est une commande, la confirmer, l'annuler, ou changer son adresse, "
                              "son créneau ou ses quantités. Je réponds aussi aux questions sur la livraison, les retours, "
                              "le paiement et la garantie.", state, memory)
        if topic == "identite":
            return self._then("Je suis Filindra, l'assistante vocale de la boutique, un programme et non une personne. "
                              + ASSISTANT, state, memory)
        if topic == "disponibilite":
            return self._then(f"{ASSISTANT} Je peux vous aider dès maintenant. {ADVISORS}", state, memory)
        if topic == "conseiller":
            text = "Je ne peux pas vous transférer directement à une personne. " + self._advisors()
            if offer is not None:                                          # « parler à quelqu'un pour annuler »
                return Reply(f"{text} Je peux aussi m'en charger maintenant. Souhaitez-vous {request_verb(offer)} ?", "offer",
                             offer=offer)
            return self._then(f"{text} De mon côté, je peux vous aider dès maintenant.", state, memory)
        last = memory.last_decision                                        # « pourquoi ? »
        if last is not None and last.kind is K.REFUSED:
            rule = "annulation_conditions" if last.data.get("alternative") in ("retour", "retour_30_jours") else "modification_conditions"
            return self._then(self._fact(rule), state, memory)
        if last is not None and last.kind in (K.ASK_IDENTITY, K.IDENTITY_FAILED, K.ASK_REPHRASE, K.LOCKED):
            return self._then("C'est pour protéger vos commandes : ces trois informations m'assurent que je parle bien "
                              "à la personne qui a commandé.", state, memory)
        if state.pending_action is not None:
            return self._then("Parce que je ne change jamais une commande sans votre accord.", state, memory)
        return self._not_understood(state, memory)


# ---------------------------------------------------------------------- reformulation par Qwen (facultative)
_STATES = re.compile(r"\b(annul|confirm|expedi|livr|rembours|modifi|attente|verifi|retour|gratuit|garanti|echange|repar)\w*")
_NEGATION = re.compile(r"\b(?:ne|n|pas|plus|non|aucun\w*|jamais|rien|impossible)\b")
#: réponses qui engagent une action ou l'identité : jamais reformulées par un modèle
REWORDABLE = {K.FAQ_ANSWER, K.ORDER_INFO, K.OFF_TOPIC, K.GREETING}


def faithful(reference: str, generated: str) -> bool:
    """Accepte une reformulation seulement si elle contient exactement les mêmes faits."""
    if not generated.strip() or len(generated) > 1.6 * len(reference) + 20:
        return False
    numbers = lambda t: sorted(re.findall(r"\d+", t))  # noqa: E731
    states = lambda t: {m[1] for m in _STATES.finditer(fold(t))}  # noqa: E731
    names = lambda t: {fold(w) for w in re.findall(r"(?<![.!?] )(?<!^)\b[A-ZÉ][\w-]+", t)}  # noqa: E731
    negated = lambda t: len(_NEGATION.findall(fold(t))) > 0  # noqa: E731
    return (numbers(reference) == numbers(generated) and states(reference) == states(generated)
            and names(generated) <= {fold(w) for w in re.findall(r"[\w-]+", reference)}
            and negated(reference) == negated(generated) and reference.rstrip().endswith("?") == generated.rstrip().endswith("?"))
