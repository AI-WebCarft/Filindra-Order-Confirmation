"""Réponses en français construites par gabarits à partir des décisions de la politique.

Utilisées par les configurations B (NLU scratch) et A1 (Qwen-NLU) : seule la compréhension
diffère entre les deux, la formulation est identique (§2.7). Les gabarits n'affirment
que ce que la décision contient : aucune information inventée.
"""

from __future__ import annotations

from voice_secretary.dialogue.policy import Decision, DecisionKind as K
from voice_secretary.opening_hours import ADVISORS
from voice_secretary.orders.models import DELIVERY_SLOTS

WELCOME = ("Bonjour, je suis votre assistante virtuelle, disponible 24 heures sur 24 et 7 jours sur 7. "
           "Si votre demande nécessite un conseiller humain, notre équipe est disponible du lundi au samedi, "
           "de 9 heures à 19 heures. Que puis-je faire pour vous ?")

#: Accueil de Filindra (appel de confirmation de commande), mot pour mot ; affiché et prononcé à l'identique.
CONTACT_QUESTION = "Est-ce que je suis bien en communication avec la personne ayant passé cette commande ?"
GREETING = ("Bonjour !!!\nJ’espère que vous allez bien !\nJe suis Filindra, l’agente chargée de la confirmation des commandes.\n"
            "Je vous contacte aujourd’hui au sujet d’une commande que vous avez récemment passée sur notre boutique.\n"
            + CONTACT_QUESTION)

STATUS_LABELS = {
    "en_attente": "en attente de confirmation",
    "confirmee": "confirmée",
    "expediee": "expédiée",
    "livree": "livrée",
    "annulee": "annulée",
}
FIELD_LABELS = {
    "numero_commande": "le numéro de commande",
    "nom": "votre nom",
    "code_postal": "votre code postal",
    "champ": "ce que vous souhaitez modifier (adresse, créneau ou quantité)",
    "nouvelle_valeur": "la nouvelle valeur",
    "article": "l'article concerné",
    "adresse_complete": "l'adresse complète, avec le numéro, la rue et le code postal",
    "creneau": "le créneau souhaité (matin, après-midi ou soirée)",
}
REFUSAL_LABELS = {
    "commande_introuvable": "Je ne trouve pas cette commande parmi les vôtres.",
    "deja_confirmee": "Cette commande est déjà confirmée.",
    "deja_expediee": "Cette commande a déjà été expédiée, je ne peux plus la modifier ni l'annuler.",
    "deja_livree": "Cette commande a déjà été livrée.",
    "deja_annulee": "Cette commande est déjà annulée.",
    "commande_annulee": "Cette commande a été annulée, elle ne peut plus être modifiée.",
    "quantite_apres_confirmation": "La quantité ne peut plus être modifiée une fois la commande confirmée.",
    "champ_non_modifiable": "Je peux seulement modifier l'adresse, le créneau de livraison ou la quantité.",
    "valeur_identique": "C'est déjà la valeur enregistrée, il n'y a rien à changer.",
    "quantite_invalide": "La quantité doit être comprise entre 1 et 10.",
    "identite_non_valide": "Je ne peux pas effectuer cette action : l'identité n'est plus valide.",
}
REPHRASE_BY_SLOT = {
    "code_postal": ("Je n'ai pas bien compris votre code postal : il doit comporter 5 chiffres. "
                    "Pouvez-vous le répéter, chiffre par chiffre si possible ?"),
    "numero_commande": "Je n'ai pas bien compris le numéro de commande. Pouvez-vous le répéter ?",
    "nom": "Je n'ai pas bien compris votre nom. Pouvez-vous le répéter ?",
}
ALTERNATIVE_LABELS = {
    "retour": "Vous pourrez faire un retour gratuit dès réception, dans les 30 jours.",
    "retour_30_jours": "Vous pouvez la retourner gratuitement dans les 30 jours suivant la livraison.",
    "annuler_puis_recommander": "Vous pouvez annuler la commande et en passer une nouvelle.",
}


def euros(cents: int) -> str:
    return f"{cents // 100},{cents % 100:02d} €"


def _items(order: dict) -> str:
    parts = [f"{i['quantity']} × {i['product']}" if i["quantity"] > 1 else i["product"].lower()
             for i in order["items"]]
    return ", ".join(parts)


def _order_summary(order: dict) -> str:
    return f"la commande {order['order_id']} ({_items(order)}, {euros(order['total_cents'])})"


def _action_question(data: dict) -> str:
    order = data["commande"]
    summary = _order_summary(order)
    action = data["action"]
    if action == "annuler":
        return f"Je vais annuler {summary}. Confirmez-vous l'annulation ?"
    if action == "confirmer":
        return f"Je vais confirmer {summary}. Confirmez-vous ?"
    if action == "modifier_adresse":
        return (f"Je vais remplacer l'adresse de livraison de la commande {order['order_id']} par : "
                f"{data['nouvelle_valeur']}. Confirmez-vous ?")
    if action == "modifier_creneau":
        return (f"Je vais programmer la livraison de la commande {order['order_id']} "
                f"{DELIVERY_SLOTS[data['nouvelle_valeur']]}. Confirmez-vous ?")
    if action == "modifier_quantite":
        return (f"Je vais passer la quantité de « {data['article']} » à {data['nouvelle_valeur']} "
                f"pour la commande {order['order_id']}. Confirmez-vous ?")
    return "Confirmez-vous cette action ?"  # pragma: no cover


def _executed(data: dict) -> str:
    action, oid = data["action"], data["order_id"]
    if action == "annuler":
        return (f"C'est fait, la commande {oid} est annulée. Le remboursement sera effectué "
                "sous 5 jours ouvrés. Puis-je faire autre chose pour vous ?")
    if action == "confirmer":
        return f"C'est fait, la commande {oid} est confirmée. Puis-je faire autre chose pour vous ?"
    return f"C'est fait, la commande {oid} a été modifiée. Puis-je faire autre chose pour vous ?"


def _missing(fields: list[str]) -> str:
    labels = [FIELD_LABELS.get(f, f) for f in fields]
    if len(labels) == 1:
        return labels[0]
    return ", ".join(labels[:-1]) + " et " + labels[-1]


def render(decision: Decision) -> str:
    d, k = decision.data, decision.kind
    prefix = ""
    if decision.identity_verified_now and k is not K.IDENTITY_VERIFIED:
        prefix = "Merci, votre identité est vérifiée. "
    if decision.pending_abandoned and k is not K.ACTION_ABANDONED:
        prefix = "J'annule l'action précédente. " + prefix

    if k is K.GREETING:
        text = "Bonjour ! Comment puis-je vous aider avec votre commande ?"
    elif k is K.GOODBYE:
        text = "Merci de votre appel, au revoir et bonne journée !"
    elif k is K.OFF_TOPIC:
        text = ("Je suis désolée, je ne peux vous aider que pour vos commandes et les questions "
                "sur la boutique. Que souhaitez-vous faire ?")
    elif k is K.FAQ_ANSWER:
        text = d["reponse"] + " Avez-vous une autre question ?"
    elif k is K.FAQ_UNKNOWN:
        text = "Je n'ai pas cette information. " + ADVISORS
    elif k is K.ASK_REPHRASE:
        text = REPHRASE_BY_SLOT.get(d.get("slot", ""),
                                    "Je n'ai pas bien compris. Pouvez-vous reformuler, s'il vous plaît ?")
    elif k is K.ASK_IDENTITY:
        text = ("Pour des raisons de sécurité, j'ai besoin de vérifier votre identité. "
                f"Pouvez-vous me donner {_missing(d['manquants'])} ?")
    elif k is K.IDENTITY_CHECK:
        text = (f"J'ai noté la commande {d['numero_commande']}, au nom de {d['nom']}, "
                f"code postal {' '.join(d['code_postal'])}. Est-ce exact ?")
    elif k is K.IDENTITY_CORRECTION:
        text = "Quelle information dois-je corriger : le numéro de commande, le nom ou le code postal ?"
    elif k is K.IDENTITY_FAILED:
        n = d["essais_restants"]
        text = (f"Ces informations ne correspondent pas. Il vous reste {n} essai{'s' if n > 1 else ''}. "
                "Quelle information voulez-vous corriger : le numéro de commande, le nom ou le code postal ?")
    elif k is K.IDENTITY_VERIFIED:
        if d.get("deja_verifie"):
            text = "Votre identité est déjà vérifiée. Que souhaitez-vous faire ?"
        else:
            text = f"Merci {d['prenom']}, votre identité est vérifiée. Que souhaitez-vous faire ?"
    elif k is K.LOCKED:
        text = ("Pour votre sécurité, je ne peux plus accéder aux commandes pendant cet appel. "
                f"{ADVISORS} Je peux encore répondre à vos questions générales.")
    elif k is K.NEED_INFO:
        text = f"Pouvez-vous me préciser {_missing(d['manquants'])} ?"
        if d.get("articles"):
            text += " Les articles de la commande sont : " + ", ".join(d["articles"]) + "."
    elif k is K.ORDER_INFO:
        o = d["commande"]
        text = (f"Votre commande {o['order_id']} ({_items(o)}, {euros(o['total_cents'])}) est "
                f"{STATUS_LABELS[o['status']]}. Livraison prévue {DELIVERY_SLOTS[o['delivery_slot']]}, "
                f"au {o['delivery_address']}. Puis-je faire autre chose pour vous ?")
    elif k is K.REFUSED:
        text = REFUSAL_LABELS.get(d.get("raison", ""), "Je ne peux pas effectuer cette action.")
        if d.get("alternative"):
            text += " " + ALTERNATIVE_LABELS.get(d["alternative"], "")
    elif k is K.CONFIRMATION_REQUIRED:
        text = _action_question(d)
    elif k is K.EXECUTED:
        text = _executed(d)
    elif k is K.ACTION_ABANDONED:
        text = "Très bien, je n'effectue aucune modification. Puis-je faire autre chose pour vous ?"
    elif k is K.NOTHING_PENDING:
        text = "Il n'y a aucune action en attente de confirmation. Que souhaitez-vous faire ?"
    else:  # pragma: no cover
        text = "Que puis-je faire pour vous ?"
    return (prefix + text).strip()
