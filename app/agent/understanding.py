"""De la proposition du NLU à une demande sûre, en tenant compte de la conversation.

Le modèle propose, ce module vérifie, la politique décide. Au moindre doute, le résultat est une QUESTION au client,
jamais une action :
- une action (annuler, confirmer, modifier) exige des mots qui la demandent vraiment, en plus du modèle : le NLU scratch
  peut se tromper avec 100 % de confiance (mesuré sur data/nlu/val.jsonl) ;
- un numéro ou un nom absent de la phrase est écarté ; deux numéros de commande font poser la question ;
- un « oui » ne vaut que s'il est explicite, sans réserve, et répond à la dernière question posée.
Aucune écriture n'est possible ici : seule la politique (src/) délivre les autorisations.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from agent import evidence as ev
from voice_secretary.dialogue.policy import Decision
from voice_secretary.dialogue.state import DialogueState
from voice_secretary.nlu.base import Intent as I, NLUResult, SlotType as S
from voice_secretary.orders.actions import ActionType, OrderAction
from voice_secretary.orders.faq import FAQ
from voice_secretary.orders.models import Order
from voice_secretary.text.normalize import fold

MIN_ACTION_CONFIDENCE = 0.9      # en dessous, une action est toujours vérifiée auprès du client


class AgentDecision(str, Enum):
    """Réponses sans effet, propres à la conversation (la politique n'est pas sollicitée)."""

    CLARIFY = "clarification"
    INFO = "information"


@dataclass
class Memory:
    """Contexte de la conversation, en plus de l'état de sécurité tenu par la politique."""

    asked_action: OrderAction | None = None      # action dont la confirmation vient d'être demandée
    need: dict[str, Any] | None = None           # ce qui manque pour la modification en cours
    offer: NLUResult | None = None               # demande proposée : « Souhaitez-vous annuler… ? »
    question: str | None = None                  # dernière question : confirm, offer, identity, identity_check, info, else
    expected: list[str] = field(default_factory=list)
    partial: dict[S, str] = field(default_factory=dict)   # modification en cours de précision
    focus: str | None = None                     # question précise à traiter une fois l'identité vérifiée
    carry: NLUResult | None = None               # demande comprise, il ne manque que le bon numéro
    last_reply: str = ""
    last_decision: Decision | None = None
    voice: bool = False                          # le client a parlé au micro pendant cet appel
    misses: int = 0                              # incompréhensions de suite : jamais un essai de sécurité
    silences: int = 0                            # relances de suite restées sans réponse
    tries: Counter = field(default_factory=Counter)     # fois où chaque information d'identité a été redemandée
    used: Counter = field(default_factory=Counter)
    known_order: int | None = None               # commande déjà décrite au client
    contact: bool | None = True                  # None : la personne n'a pas encore dit si elle a passé la commande


@dataclass
class Reading:
    proposal: NLUResult | None = None
    decision: Decision | None = None             # clarification ou information : la politique n'est pas appelée
    focus: str | None = None
    offer: NLUResult | None = None               # demande probable, à faire valider par le client
    carry: NLUResult | None = None
    notes: list[str] = field(default_factory=list)      # corrections apportées au modèle, pour le journal
    drop_deferred: bool = False                  # le client renonce à la demande mise de côté
    correct: list[str] = field(default_factory=list)    # informations d'identité que le client dit mal notées
    contact: bool | None = None                  # True : la personne dit avoir passé la commande


ACTION_INTENTS = {I.ANNULER_COMMANDE, I.CONFIRMER_COMMANDE, I.MODIFIER_COMMANDE}
_ACTION_WORDS = {
    ActionType.CANCEL: frozenset("annule annulez annuler annulation l commande cette ma".split()),
    ActionType.CONFIRM: frozenset("confirme confirmez confirmer confirmation valide validez commande cette ma".split()),
    ActionType.MODIFY_ADDRESS: frozenset("modifie modifiez modifier change changez changer adresse cette nouvelle commande".split()),
    ActionType.MODIFY_SLOT: frozenset("modifie modifiez modifier change changez changer creneau ce nouveau commande".split()),
    ActionType.MODIFY_QUANTITY: frozenset("modifie modifiez modifier change changez changer quantite cette nouvelle commande".split()),
}
_CANCEL = re.compile(r"\b(annul\w*|supprim\w* (?:ma|la|cette) commande|(?:ne |n en )?(?:en )?veux plus)\b")
_CONFIRM = re.compile(r"\b(confirm\w*|valid\w*)\b")
_MODIFY = re.compile(r"\b(chang\w*(?! d avis)|modif\w*|remplac\w*|deplac\w*|decal\w*|(?<!vous )livrez|livree? (?:le|l|en|plutot)|quantite|"
                     r"au lieu|nouvelle adresse|mettez|passez(?= (?:la |le |l |de |a |au |en |du )?(?:quantite|creneau|adresse|livraison|\d|un|deux|trois|quatre|cinq|matin|soir|apres)))\b")
#: « passez-moi un humain », « je voudrais parler à quelqu'un », « contacter le service client »
_PERSON = r"(?:conseill\w+|humains?|vraie personne|une personne|quelqu un|un responsable|un agent|operat\w+|service client\w*)"
_HUMAN = re.compile(rf"\b(?:parl\w*|pass\w*|joindre|contact\w*|appel\w*|transfer\w*|relation|voudrais|veux|souhait\w*|besoin|avoir|"
                    rf"mettez|aide\w*)\b.*\b{_PERSON}\b|^(?:un |une |le )?{_PERSON}(?: s il vous plait)?$")
#: « êtes-vous disponible la nuit ? », « jusqu'à quelle heure peut-on appeler ? »
_AVAILABLE = re.compile(r"\b(?:etes vous|vous etes|es tu|tu es) (?:disponible|ouvert|la )|\bdisponibles? (?:quand|24|la nuit|le|a quelle)|"
                        r"\b24 ?(?:h|heures)(?: sur)? 24\b|\b7 jours sur 7\b")
#: le client conteste ce qui vient d'être relu
_WRONG = re.compile(r"\b(?:faux|fausse|incorrecte?|inexacte?|erreur|trompee?s?|mauvais\w*|corrig\w*|mal (?:note|compris|entendu)\w*|"
                    r"pas (?:bon|bonne|exacte?|correcte?|ca|juste|le bon|la bonne|mon|ma))\b")
_FIELDS = (("numero_commande", r"\b(?:numero|commande)\b"), ("nom", r"\b(?:nom|prenom)\b"), ("code_postal", r"\b(?:code|postal|postale)\b"))
#: « pas la peine d'annuler », « n'annulez pas », « surtout ne changez rien »
_NOT_BEFORE = r"\b(?:pas|jamais|inutile|sans|surtout ne|(?<!veux )plus)\b(?:\s+\w+){0,3}\s+"
_NEGATED = {
    I.ANNULER_COMMANDE: re.compile(_NOT_BEFORE + r"annul|\bn annul\w*|\bne (?:l |la |le |les )?annul\w*"),
    I.CONFIRMER_COMMANDE: re.compile(_NOT_BEFORE + r"(?:confirm|valid)|\bne (?:l |la |le |les )?(?:confirm|valid)\w*"),
    I.MODIFIER_COMMANDE: re.compile(_NOT_BEFORE + r"(?:chang|modif)|\bne (?:l |la |le |les )?(?:chang|modif)\w*"),
}
#: « change le nom », « corrigez le code postal » : le client corrige une information d'identité, il ne modifie pas sa commande
_FIX_IDENTITY = re.compile(r"\b(?:chang|modif|corrig|rectifi|remplac)\w*\s+(?:(?:le|la|l|mon|ma|de|du|votre)\s+)?"
                           r"(?:nom|prenom|code postal|code|numero)\b")
#: « elle n'est pas là », « il est au travail », « rappelez plus tard »
_AWAY = re.compile(r"\b(?:pas (?:la|ici|disponible|present\w*|a la maison)|absente?|indisponible|sorti\w*|au travail|occupee?|"
                   r"rappel\w*|plus tard|en voyage|en deplacement|dort)\b")
#: « non », « ce n'est pas moi », « c'est son mari », « vous vous êtes trompée de numéro »
_NOT_ME = re.compile(r"^(?:non|nan)\b|\b(?:pas moi|ce n est pas (?:moi|elle|lui|la personne)|c est (?:son|sa|mon|ma) \w+|"
                     r"je suis (?:son|sa) \w+|mauvais numero|erreur de numero|(?:vous )?vous (?:etes )?trompe\w*)\b")
#: demande formulée (« je voudrais », « pouvez-vous ») : un verbe seul (« modifier ») ne remplace jamais la demande en cours
_EXPLICIT = re.compile(r"\b(?:je (?:veux|voudrais|souhaite\w*|aimerais|desire|prefere\w*)|j aimerais|pouvez vous|peux tu|"
                       r"il faut|faudrait|merci de)\b")
#: changement d'avis explicite : « finalement », « plutôt », « en fait » ; sans lui, la demande initiale est gardée
_SWITCH = re.compile(r"\b(?:finalement|plutot|en fait|a la place|au lieu d|change d avis|autre chose|non je (?:veux|voudrais))\b")
_GIVE_UP = re.compile(r"\b(laiss\w* tomber|oubli\w*(?: ca)?$|(?:finalement|en fait) non|j ai change d avis|non finalement|c est pas la peine)\b")
#: sujets que le score par mots-clés confond avec « livraison »
_FAQ_SUBJECTS = (
    ("frais", r"\bfrais\b|livraison.*(?:gratuite|coute|prix)|(?:coute|prix|payer).*livraison"),
    ("remboursement", r"\brembours"),
    ("garantie", r"\b(?:garanti\w*|en panne|defectueu\w*|casse\w*)\b"),
    ("retourner", r"\b(?:retourne\w*|renvoye\w*|faire un retour|les retours)\b"),
)
#: sujets proches d'un mot-clé de la FAQ, mais dont elle ne dit rien
_UNKNOWN_TO_FAQ = re.compile(r"livre\w* (?:a|au|en|aux|dans) (?!domicile|temps|avance|retard|quel)\w+|\b(?:magasin|etranger|"
                             r"promo\w*|reduction|code promo|facture|stock|taille|couleur)\b")
_DAYS = re.compile(r"\b(demain|lundi|mardi|mercredi|jeudi|vendredi|samedi|dimanche|semaine|date|jour)\b")

# Questions sur la commande : la réponse vient toujours des données réelles.
_TOPICS = (
    ("possible_annuler", r"(?:puis je|peut on|possible|je peux|encore|temps).*annul"),
    ("possible_modifier", r"(?:puis je|peut on|possible|je peux|encore|temps).*(?:modif|chang)"),
    ("date", r"quand.*(?:j ai|ai je|avais je) (?:passe |fait |commande)|date de (?:ma |la )?commande"),
    ("prix", r"\b(?:montant|total|prix)\b|combien.*(?:coute|fait|paye|doi[st])"),
    ("articles", r"(?:quels?|quelle|liste).*(?:articles?|produits?)|qu ai je commande|j ai commande quoi|contenu|"
                 r"qu est ce (?:que j ai|qu il y a)|il y a quoi"),
    ("adresse", r"(?:quelle|quel|laquelle|rappel\w*|ou).*(?:adresse|livree? ?$)|adresse.*(?:enregistre|avez vous)"),
    ("creneau", r"\bdate prevue|(?:quand|quelle heure|quel (?:creneau|moment|jour)).*(?:livr|recev|arriv|creneau)|(?:creneau|livraison).*prevue?|(?:livr|recev|arriv)\w*.*(?:quand|quelle heure|quel jour)"),
    ("statut", r"ou en est|ou est (?:ma|mon)|statut|(?:pas|jamais) (?:encore |ete )?(?:recue?|arrivee?|livree?)\b|expediee? ?$|suivi de ma|"
               r"\b(?:informations?|renseignements?|nouvelles|details?)\b.*\b(?:ma|la|cette) commande|(?:informations?|renseignements?) sur ma livraison"),
    ("autres", r"(?:mes|autres?|d autres) commandes?"),
)
_TALK = (
    ("repeter", r"\b(?:repet\w*|redi(?:re|tes)|pas (?:bien )?(?:entendu|compris))\b|^(?:pardon|comment|quoi)$"),
    ("recapitulatif", r"recapitul|resum|qu avez vous fait|ou en (?:est on|sommes nous)|"
                      r"est ce (?:que c est )?(?:bien )?(?:fait|pris en compte)|c est (?:bien )?(?:fait|annule|pris en compte)$"),
    ("aide", r"(?:que|qu est ce que) (?:pouvez vous|peux tu|vous pouvez|tu peux|savez vous)|a quoi (?:servez|sers)|comment pouvez vous m aider"),
    ("disponibilite", _AVAILABLE.pattern),
    ("identite", r"\b(?:qui etes vous|un robot|une machine|une vraie personne|etes vous humain\w*|intelligence artificielle)\b"),
)


def clarify(reason: str, **data: Any) -> Decision:
    return Decision(AgentDecision.CLARIFY, {"raison": reason, **data})


def inform(topic: str, **data: Any) -> Decision:
    return Decision(AgentDecision.INFO, {"sujet": topic, **data})


def proposal_of(action: OrderAction, article: str | None = None) -> NLUResult:
    """Action abandonnée → même demande, à reproposer (elle repassera par tous les contrôles)."""
    slots = {S.NUMERO_COMMANDE: str(action.order_id)}
    field_of = {ActionType.MODIFY_ADDRESS: "adresse", ActionType.MODIFY_SLOT: "creneau", ActionType.MODIFY_QUANTITY: "quantite"}
    if action.action_type in field_of:
        slots |= {S.CHAMP: field_of[action.action_type], S.NOUVELLE_VALEUR: action.new_value or ""}
        slots |= {S.ARTICLE: article} if article else {}
        intent = I.MODIFIER_COMMANDE
    else:
        intent = I.ANNULER_COMMANDE if action.action_type is ActionType.CANCEL else I.CONFIRMER_COMMANDE
    return NLUResult(intent, slots, "contexte")


def _topic(table, f: str) -> str | None:
    return next((name for name, pattern in table if re.search(pattern, f)), None)


def interpret(text: str, raw: NLUResult, state: DialogueState, memory: Memory, order: Order | None, faq: FAQ,
              heard: bool = True, name_sure: bool = True) -> Reading:
    """`heard` : le client a-t-il entendu la question jusqu'au bout ? Sinon son « oui » ne confirme rien.
    `name_sure` : faux si stt-scratch a transcrit le nom librement (« elle heur ») ; on le redemande alors."""
    f, notes = fold(text), []
    name = raw.model_name
    question = text[:200]                                   # longueur maximale d'un slot pour la politique
    result = lambda intent, slots=None, **kw: Reading(  # noqa: E731
        NLUResult(intent, slots or {}, name, raw.confidence, raw.raw_output), notes=notes, **kw)
    ask = lambda reason, **data: Reading(decision=clarify(reason, **data), notes=notes)  # noqa: E731

    def offer(intent: I, slots: dict[S, str]) -> Reading:
        """Demande probable mais pas certaine : on la vérifie auprès du client avant de la traiter."""
        return Reading(decision=clarify("intention_incertaine", intention=intent.value), notes=notes,
                       offer=NLUResult(intent, slots, name))

    wanted = _actions(f, text)
    if I.MODIFIER_COMMANDE in wanted and _FIX_IDENTITY.search(f):
        wanted.discard(I.MODIFIER_COMMANDE)
        notes.append("« changer » porte sur une information d'identité : correction, pas une modification de commande")
    if _HUMAN.search(f) and not re.search(r"\b(?:etes vous|vous etes)\b", f):                                    # avant tout le reste : jamais une modification de commande
        wanted.discard(I.MODIFIER_COMMANDE)
        wanted = {i for i in wanted if not _NEGATED[i].search(f)}
        intent = next(iter(wanted)) if len(wanted) == 1 else None
        return Reading(decision=inform("conseiller"), notes=notes, offer=NLUResult(intent, {}, name) if intent else None)
    talk = _topic(_TALK, f)
    if talk and not (talk == "recapitulatif" and state.pending_action):
        return Reading(decision=inform(talk), notes=notes)
    if re.search(r"^(?:mais |et )?pourquoi\b", f) and len(f.split()) <= 6:
        return Reading(decision=inform("pourquoi"), notes=notes)

    if memory.question == "contact" and memory.contact is None and (found := _contact_answer(text, f, raw, wanted, notes)):
        return found

    products = [i.product for i in order.items] if order else []
    change = _modification(text, f, raw, memory, products, bool(wanted & {I.MODIFIER_COMMANDE}))

    # ------------------------------------------------------------ réponse à une demande de confirmation
    pending = state.pending_action
    if pending is not None:
        allowed = _ACTION_WORDS[pending.action.action_type] | {str(pending.action.order_id)}
        if ev.is_yes(text, allowed):
            if memory.question != "confirm" or memory.asked_action != pending.action:
                return ask("confirmation_incertaine")     # le « oui » ne répond pas à cette question
            if not heard:
                return ask("question_non_entendue")
            return result(I.AFFIRMER)
        if ev.is_no(text) or (raw.intent is I.NIER and not change and not wanted and not ev.mentions_yes(text)):
            return result(I.NIER)
        if any(p.search(f) for p in _NEGATED.values()) and not change:
            return result(I.NIER)
        starts_new = bool(change or wanted or ev.is_question(text) or _topic(_TOPICS, f))
        if not starts_new and raw.intent not in (I.AU_REVOIR, I.QUESTION_FAQ):
            notes.append("réponse à la confirmation jugée non explicite")
            return ask("confirmation_incertaine")
        if wanted and not change and ev.mentions_yes(text) and not ev.WANTS.search(f):
            notes.append("accord donné pour une autre action que celle demandée")
            return ask("confirmation_incertaine")          # « oui je confirme l'annulation » pour un changement de créneau
        if change and ev.mentions_yes(text):
            notes.append("accord accompagné d'un changement : nouvelle demande")
    elif _reviewing(state) and (found := _identity_answer(text, f, raw, state, memory, result, ask, notes, heard)):
        return found
    elif memory.offer is not None and memory.question == "offer":
        if ev.is_yes(text, frozenset().union(*_ACTION_WORDS.values())):
            notes.append("le client accepte la demande proposée")
            return Reading(memory.offer, notes=notes)
        if ev.is_no(text):
            kept = state.deferred_request
            if kept is not None and kept.intent is not memory.offer.intent:      # refus du changement : la demande initiale reste
                return Reading(decision=clarify("demande_gardee", intention=kept.intent.value), notes=notes)
            return Reading(decision=clarify("proposition_refusee"), notes=notes, drop_deferred=True)
    elif memory.question == "info" and len((memory.need or {}).get("articles", ())) == 1 and memory.partial and ev.is_yes(text):
        return result(I.MODIFIER_COMMANDE, {**memory.partial, S.ARTICLE: memory.need["articles"][0]})
    elif memory.question == "else" and (ev.is_no(text) or re.search(r"\bc est tout\b", f)) and not wanted:
        return result(I.AU_REVOIR)
    elif memory.question == "else" and ev.is_yes(text):
        return ask("je_vous_ecoute")
    elif ev.is_yes(text):
        return result(I.AFFIRMER)                          # rien en attente : la politique répondra qu'il n'y a rien à confirmer
    elif _GIVE_UP.search(f) and not wanted and not change:
        return Reading(decision=clarify("demande_abandonnee"), notes=notes, drop_deferred=True)

    if re.fullmatch(r"(?:ok |d accord |tres bien |super |parfait )?merci(?: (?:beaucoup|bien|a vous|madame))*", f):
        return Reading(decision=clarify("remerciement"), notes=notes)

    # ------------------------------------------------------------ actions niées, multiples
    negated = [i for i, p in _NEGATED.items() if p.search(f)]
    wanted -= set(negated)
    if negated and not wanted and not change:
        return Reading(decision=clarify("action_niee", action=negated[0].value), notes=notes, drop_deferred=True)
    if wanted and re.search(r"\btoutes? (?:les|mes|leurs) commandes\b", f):
        return ask("une_commande_a_la_fois")
    if len(wanted) > 1:
        return ask("plusieurs_actions", actions=sorted(i.value for i in wanted))

    # ------------------------------------------------------------ identité et numéro de commande
    who = ev.identity(text, raw.slots.get(S.NOM), [] if state.is_verified else memory.expected)
    if len(who.order) > 1:
        carry = NLUResult(next(iter(wanted)), {}, name) if wanted else memory.carry
        return Reading(decision=clarify("plusieurs_commandes", numeros=list(who.order)), carry=carry, notes=notes)
    if len(who.postal) > 1 and not state.is_verified:
        return ask("nombre_illisible", attendu=["code_postal"])
    if wanted and not change and not who.order and (who.unreadable or (state.is_verified and who.postal)):
        # « annulez la 104 » : ne jamais se rabattre sur la commande en cours
        return Reading(decision=clarify("nombre_illisible", attendu=["numero_commande"]), notes=notes,
                       carry=NLUResult(next(iter(wanted)), {}, name))
    slots: dict[S, str] = {}
    if who.order:
        slots[S.NUMERO_COMMANDE] = who.order[0]
    if not state.is_verified:
        if who.postal:
            slots[S.CODE_POSTAL] = who.postal[0]
        if who.name and not name_sure:
            notes.append(f"nom transcrit sans certitude, redemandé : « {who.name} »")
        elif who.name and not (wanted and len(who.name.split()) > 4):
            slots[S.NOM] = who.name.title() if who.name.islower() else who.name      # stt-scratch écrit sans majuscules
    for key in (S.NUMERO_COMMANDE, S.CODE_POSTAL, S.NOM):
        if raw.slots.get(key) and raw.slots[key] != slots.get(key):
            notes.append(f"{key.value} : modèle « {raw.slots[key]} », retenu « {slots.get(key, 'rien')} »")
    gives_identity = not state.is_verified and bool(slots)
    if memory.carry is not None and who.order and not wanted and not change:
        return result(memory.carry.intent, {**memory.carry.slots, **slots})
    if who.unreadable and not slots and not state.is_verified and (memory.expected or raw.intent is I.FOURNIR_IDENTITE):
        return ask("nombre_illisible", attendu=memory.expected)

    # ------------------------------------------------------------ questions
    if ev.is_question(text) and _UNKNOWN_TO_FAQ.search(f):
        return result(I.QUESTION_FAQ)                      # sans sujet : la politique répond qu'elle ne sait pas
    if re.search(r"\b(?:cheques?|paypal|virement|especes|paye\w* en)\b", f) and not wanted:
        return result(I.QUESTION_FAQ, {S.SUJET: "paiement"})
    topic = _topic(_TOPICS, f)
    informative = bool(re.search(r"\b(?:comment|condition\w*|politique|savoir|connaitre|dites moi|renseigne\w*)\b", f))
    asks = ev.is_question(text) or informative
    subject = _topic(_FAQ_SUBJECTS, f)
    if subject and not change and not (wanted and ev.WANTS.search(f)) and not gives_identity:
        return result(I.QUESTION_FAQ, {S.SUJET: subject})
    if asks and not (wanted and ev.WANTS.search(f) and not informative and not (topic or "").startswith("possible")):
        if topic and not state.is_verified and not slots and state.deferred_request is not None and "livraison" not in f:
            return ask("apres_identite")                   # la demande en cours n'est pas remplacée
        about_order = order is not None or S.NUMERO_COMMANDE in slots or re.search(r"\b(?:ma|mes|mon) (?:commande|colis|livraison)|\bdate prevue", f)
        if topic and about_order and not (topic.startswith("possible") and order is None) and "frais" not in f:
            return result(I.STATUT_COMMANDE, slots, focus=topic)
        entry = faq.answer(raw.slots.get(S.SUJET, "")) if raw.intent is I.QUESTION_FAQ else None
        if entry or faq.answer(text):
            return result(I.QUESTION_FAQ, {S.SUJET: raw.slots[S.SUJET] if entry else question})
        if raw.intent in ACTION_INTENTS | {I.QUESTION_FAQ}:
            return result(I.QUESTION_FAQ, {S.SUJET: question})  # la FAQ ne connaît pas la réponse : on le dit
    if (topic in ("statut", "autres") or "date prevue" in f) and not wanted and not change:
        return result(I.STATUT_COMMANDE, slots, focus=topic)

    # ------------------------------------------------------------ actions
    if memory.partial.get(S.CHAMP) == "creneau" and _DAYS.search(f) and not change:
        return ask("jour_non_modifiable")
    if change.get("conflit"):
        return ask(change["conflit"])
    if change and (I.MODIFIER_COMMANDE in wanted or raw.intent is I.MODIFIER_COMMANDE or memory.partial or pending):
        merged = {**{k: v for k, v in memory.partial.items()}, **change, **slots}
        return result(I.MODIFIER_COMMANDE, merged)
    if wanted:
        intent = next(iter(wanted))
        agrees = raw.intent is intent or (raw.intent is I.FOURNIR_IDENTITE and gives_identity) or \
            (raw.intent is I.AFFIRMER and intent is I.CONFIRMER_COMMANDE)
        sure = raw.confidence is None or raw.confidence >= MIN_ACTION_CONFIDENCE
        if intent is I.MODIFIER_COMMANDE and _DAYS.search(f) and not change:
            return ask("jour_non_modifiable")
        before = state.deferred_request.intent if state.deferred_request is not None else None
        if before in ACTION_INTENTS and before is not intent and not _SWITCH.search(f) and not \
                (_EXPLICIT.search(f) and not gives_identity):
            # la demande mise de côté n'est remplacée que sur une demande explicite, jamais sur un mot isolé
            notes.append(f"{intent.value} entendu pendant la demande {before.value} : le client choisit")
            return Reading(decision=clarify("changement_intention", avant=before.value, intention=intent.value),
                           notes=notes, offer=NLUResult(intent, slots, name))
        if agrees and sure:
            return result(intent, slots)
        notes.append(f"modèle : {raw.intent.value} ({raw.confidence or 0:.2f}), phrase : {intent.value} → vérification")
        return offer(intent, slots)
    if raw.intent in ACTION_INTENTS:
        if gives_identity:
            return result(I.FOURNIR_IDENTITE, slots)
        if faq.answer(text) and not order:
            return result(I.QUESTION_FAQ, {S.SUJET: question})
        notes.append(f"{raw.intent.value} proposé sans mot qui le demande → vérification")
        return ask("non_compris") if raw.intent is I.MODIFIER_COMMANDE else offer(raw.intent, slots)

    # ------------------------------------------------------------ reste
    if gives_identity:
        return result(I.FOURNIR_IDENTITE, slots)
    if raw.intent is I.FOURNIR_IDENTITE:
        if state.is_verified and slots:
            return result(I.STATUT_COMMANDE, slots)        # autre numéro de commande du même client
        return ask("non_compris", attendu=memory.expected)
    if raw.intent is I.QUESTION_FAQ:
        sujet = raw.slots.get(S.SUJET, "")
        if not ev.is_question(text) and not faq.answer(sujet) and not faq.answer(text):
            return ask("non_compris")
        return result(I.QUESTION_FAQ, {S.SUJET: sujet if faq.answer(sujet) else question})
    if raw.intent in (I.HORS_SUJET, I.SALUTATION) and re.search(r"\bau revoir$", f):
        notes.append(f"{raw.intent.value} proposé, « au revoir » entendu")
        return result(I.AU_REVOIR)
    if raw.intent is I.AU_REVOIR and not re.search(r"\b(?:au revoir|a bientot|bonne (?:journee|soiree)|c est tout|adieu|merci|salut)\b", f):
        return ask("non_compris")
    if raw.intent is I.AFFIRMER:
        return ask("non_compris")                          # « oui » non explicite et rien à confirmer
    if raw.intent is I.HORS_SUJET and memory.expected and not ev.is_question(text) and len(f.split()) <= 3:
        return ask("non_compris", attendu=memory.expected)
    return result(raw.intent, {**slots, **({S.SUJET: raw.slots[S.SUJET]} if S.SUJET in raw.slots else {})})


def _contact_answer(text: str, f: str, raw: NLUResult, wanted: set[I], notes: list[str]) -> Reading | None:
    """Réponse à « Est-ce que je suis bien en communication avec la personne ayant passé cette commande ? ».

    Seul un « oui » clair ouvre la confirmation ; même alors, l'identité est vérifiée comme pour toute demande.
    None : le client parle d'autre chose (une demande, une question) et la conversation suit son cours normal."""
    if re.search(r"\b(?:au revoir|bonne (?:journee|soiree)|a bientot)\b", f):
        return None                                          # fin d'appel : traitée comme d'habitude
    if _AWAY.search(f):
        notes.append("personne absente : aucun détail donné, pas de rappel promis")
        return Reading(decision=clarify("contact_indisponible"), notes=notes, contact=False)
    if _NOT_ME.search(f) and not ev.mentions_yes(text):
        notes.append("pas la personne qui a commandé : aucun détail donné")
        return Reading(decision=clarify("contact_autre_personne"), notes=notes)
    if ev.is_yes(text, frozenset("c est moi bien je suis elle lui la personne meme moi meme effectivement allo".split())):
        notes.append("la personne confirme avoir passé la commande : vérification d'identité avant tout")
        return Reading(NLUResult(I.CONFIRMER_COMMANDE, {}, "contexte"), notes=notes, contact=True)
    if wanted or ev.is_question(text) or ev.mentions_yes(text) or _topic(_TOPICS, f) or _topic(_FAQ_SUBJECTS, f) or \
            raw.intent not in (I.HORS_SUJET, I.AFFIRMER, I.NIER):
        return None
    return Reading(decision=clarify("contact_a_preciser"), notes=notes)


def _reviewing(state: DialogueState) -> bool:
    """Les trois informations sont notées : il reste à les faire confirmer, ou corriger."""
    return not state.is_verified and not state.is_locked and len(state.identity_slots) == 3


def _identity_answer(text, f, raw, state, memory, result, ask, notes, heard) -> Reading | None:
    """Réponse à la relecture de l'identité ; None : la phrase parle d'autre chose ou donne une nouvelle valeur."""
    who = ev.identity(text, raw.slots.get(S.NOM), list(memory.expected))
    gives = bool(who.order or who.postal or who.name or who.unreadable)
    named = [field for field, pattern in _FIELDS if re.search(pattern, f)]
    if ev.is_yes(text, frozenset("correct correcte juste commande nom code postal numero ces informations sont".split())):
        if memory.question != "identity_check" or state.identity_review is None:
            return result(I.FOURNIR_IDENTITE)               # rien n'a été relu à cet instant : on relit d'abord
        return result(I.AFFIRMER) if heard else ask("question_non_entendue")
    denied = ev.is_no(text) or _WRONG.search(f) or raw.intent is I.NIER
    if memory.question == "identity_check" and who.name and not (who.order or who.postal or denied or re.search(r"\bnon\b", f)) \
            and len(who.name.split()) == 1 and not re.search(r"\bnom\b|\bappelle\b|\bsuis\b", f):
        notes.append("mot isolé à la relecture : jamais pris pour un nouveau nom")      # « oui, c'est exact » entendu « ex »
        return ask("non_compris", attendu=memory.expected)
    if gives or ev.is_question(text):
        return None
    if named and (denied or memory.question in ("identity", "identity_check")):
        notes.append(f"information à corriger selon le client : {', '.join(named)}")
        return Reading(correct=named, notes=notes)
    if denied:
        return result(I.NIER) if state.identity_review is not None else ask("identite_a_preciser")
    return None


def _actions(f: str, text: str) -> set[I]:
    """Actions que la phrase demande explicitement."""
    found: set[I] = set()
    if _CANCEL.search(f) and not re.search(r"\b(?:condition\w*|delai\w*|frais|politique)\b.*annul|annulation gratuite", f):
        found.add(I.ANNULER_COMMANDE)
    if _CONFIRM.search(f) and not re.search(r"confirm\w* (?:l |la |mon |cette )?annul", f):
        if re.search(r"commande|livraison|achat", f) or not ev.is_yes(text):
            found.add(I.CONFIRMER_COMMANDE)
    if _MODIFY.search(f):
        found.add(I.MODIFIER_COMMANDE)
    return found


def _modification(text: str, f: str, raw: NLUResult, memory: Memory, products: list[str], wanted: bool) -> dict:
    """Champ et nouvelle valeur dits dans la phrase, complétés par ce qui vient d'être demandé."""
    expected, relevant = memory.expected, wanted or raw.intent is I.MODIFIER_COMMANDE
    refining = memory.question == "info"
    if ev.is_question(text) and not ev.WANTS.search(f):
        return {}
    where, slots = ev.address(text), ev.delivery_slots(text)
    previous = memory.partial.get(S.NOUVELLE_VALEUR, "")
    if not where and refining and "adresse_complete" in expected and re.search(r"\d{5}", text) and previous:
        where = f"{previous} {text.strip(' .')}"           # « 12 rue des Lilas » puis « 75011 Paris »
    if where and slots:
        return {"conflit": "une_modification_a_la_fois"}
    if where:
        return {S.CHAMP: "adresse", S.NOUVELLE_VALEUR: where}
    if len(slots) > 1:
        return {"conflit": "plusieurs_creneaux"}
    if slots and (relevant or refining or re.search(r"livr|creneau|prefere|plutot", f)):
        return {S.CHAMP: "creneau", S.NOUVELLE_VALEUR: slots[0]}
    count, article = ev.quantity(text, products)
    about_quantity = memory.partial.get(S.CHAMP) == "quantite" or re.search(r"quantite|exemplaire|au lieu|\ben (?:veux|voudrais|prends|faudrait)\b", f) or \
        (article and (relevant or (ev.WANTS.search(f) and ev.find_product(text, products))))
    if count is not None and about_quantity and (relevant or refining or ev.WANTS.search(f)):
        return {S.CHAMP: "quantite", S.NOUVELLE_VALEUR: str(count), **({S.ARTICLE: article} if article else {})}
    if refining and "article" in expected and (hit := ev.find_product(text, products)):
        return {S.ARTICLE: hit}
    if relevant or refining:
        for word, champ in (("adresse", "adresse"), ("creneau", "creneau"), ("horaire", "creneau"), ("quantite", "quantite")):
            if re.search(rf"\b{word}", f):
                return {S.CHAMP: champ}
    return {}
