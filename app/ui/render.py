"""Rendu HTML du panneau d'appel à partir de la « vue » renvoyée par le service (aucune donnée inventée).

Fonctions pures, sans Gradio : testables seules. Tout texte venant du client ou des modèles est échappé.
"""

from __future__ import annotations

from html import escape

INTENTS = {
    "annuler_commande": "Annulation de commande",
    "modifier_commande": "Modification de commande",
    "statut_commande": "Suivi de commande",
    "confirmer_commande": "Confirmation de commande",
    "question_faq": "Question",
}
ACTIONS = {"annuler": "Annulation", "modifier": "Modification", "confirmer": "Confirmation"}
STATUSES = {"en_attente": "En attente", "confirmee": "Confirmée", "expediee": "Expédiée", "livree": "Livrée",
            "annulee": "Annulée"}
FIELDS = ("Demande", "Commande", "Statut", "Livraison", "Client")


def merge_card(previous: dict | None, view: dict) -> dict:
    """Mémoire de la carte (côté interface) : garde la dernière demande utile d'un tour à l'autre."""
    card = dict(previous or {})
    intent = (view.get("proposal") or {}).get("intention")
    if intent in INTENTS:
        card["demande"] = INTENTS[intent]
    pending = (view.get("security") or {}).get("action_en_attente")
    if pending:
        card["demande"] = ACTIONS.get(pending.get("action"), card.get("demande"))
    if view.get("executed"):
        card["executee"] = True
    return card


def _value(text: str | None) -> str:
    if not text:
        return '<span class="vs-placeholder" aria-label="inconnu"></span>'
    return f'<span class="vs-value">{escape(str(text))}</span>'


def render_card(view: dict | None, card: dict | None = None) -> str:
    """Carte « Demande en cours » : une barre grise tant que l'information n'est pas connue."""
    view, card = view or {}, card or {}
    sec, order = view.get("security") or {}, view.get("order")
    product = None
    if order:
        items = order.get("items") or []
        first = items[0]["product"] if items else ""
        more = f" +{len(items) - 1}" if len(items) > 1 else ""
        product = f"n° {order['order_id']}" + (f" · {first}{more}" if first else "")
    client = None
    if sec.get("client_verifie"):
        client = "Identité vérifiée"
    elif sec.get("echecs_identite"):
        client = f"Non vérifiée ({sec['echecs_identite']} échec{'s' if sec['echecs_identite'] > 1 else ''})"
    values = {
        "Demande": card.get("demande"),
        "Commande": product,
        "Statut": STATUSES.get(order.get("status"), order.get("status")) if order else None,
        "Livraison": order.get("delivery_slot") if order else None,
        "Client": client,
    }
    rows = "".join(f'<div class="vs-row"><span class="vs-label">{k}</span>{_value(values[k])}</div>' for k in FIELDS)
    badge = ""
    if sec.get("verrouille"):
        badge = '<div class="vs-badge vs-badge-error">Session verrouillée</div>'
    elif sec.get("action_en_attente"):
        badge = '<div class="vs-badge vs-badge-wait">En attente de votre confirmation</div>'
    elif view.get("executed") or card.get("executee"):
        badge = '<div class="vs-badge vs-badge-ok"><span>Action exécutée</span><span aria-hidden="true">✓</span></div>'
    return (f'<div class="vs-card"><div class="vs-card-head"><span class="vs-card-icon" aria-hidden="true">'
            f'<svg viewBox="0 0 24 24"><path d="M12 3c2.5 3 4.5 5.4 4.5 8.6A4.5 4.5 0 0 1 12 16a4.5 4.5 0 0 1-4.5-4.4'
            f'C7.5 9.9 9 8.4 10 6.8c.5 1.7 1.3 2.6 2 3 .3-2.3 0-4.3 0-6.8Z"/></svg></span>'
            f'<span class="vs-card-title">Demande en cours</span></div>{rows}{badge}</div>')


def _text(content) -> str:
    """Contenu d'un message Chatbot : chaîne, ou liste de blocs {'text': ...} (format Gradio 6)."""
    if isinstance(content, list):
        return " ".join(str(c.get("text", "")) if isinstance(c, dict) else str(c) for c in content)
    if isinstance(content, dict):
        return str(content.get("text", ""))
    return str(content or "")


def render_transcript(history: list[dict] | None, limit: int = 6) -> str:
    """Transcription : libellé en petites capitales + barre verticale colorée (dernières répliques)."""
    if not history:
        return ('<div class="vs-transcript vs-empty">Cliquez sur « Nouvel appel » pour commencer la conversation.'
                '</div>')
    parts = []
    for msg in history[-limit:]:
        bot = msg.get("role") == "assistant"
        who, cls = ("ASSISTANTE", "vs-agent") if bot else ("CLIENT", "vs-caller")
        parts.append(f'<div class="vs-line {cls}"><div class="vs-who">{who}</div>'
                     f'<div class="vs-said">{escape(_text(msg.get("content")))}</div></div>')
    return f'<div class="vs-transcript" aria-live="polite">{"".join(parts)}</div>'
