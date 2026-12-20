"""Carte « Demande en cours » : ce que le serveur sait vraiment, calculé depuis l'état de la conversation."""

from __future__ import annotations

from typing import Any

from voice_secretary.nlu.base import Intent as I

_ACTIONS = {I.ANNULER_COMMANDE: "annuler", I.CONFIRMER_COMMANDE: "confirmer", I.MODIFIER_COMMANDE: "modifier",
            I.STATUT_COMMANDE: "suivi"}


def card(session, order) -> dict[str, Any]:
    """`order` : commande du client vérifié, ou None. Avant la vérification : seulement ce que le client a dicté."""
    state, audit = session.state, session.store.audit_entries(session.state.session_id)
    request = None
    if state.pending_action is not None:
        request = {"action": state.pending_action.action.action_type.value, "status": "confirm"}
    elif state.deferred_request is not None and state.deferred_request.intent in _ACTIONS:
        request = {"action": _ACTIONS[state.deferred_request.intent], "status": "pending"}
    elif audit:
        request = {"action": audit[-1]["action"], "status": "set"}

    customer = session.store.get_customer(state.verified_customer_id) if state.is_verified else None
    given = state.identity_slots.get("numero_commande")
    said = None if state.is_verified or state.is_locked else state.identity_slots.get("nom")     # dit par le client, pas vérifié
    if order is not None:
        shown = {"id": str(order.order_id), "products": [i.product for i in order.items], "total_cents": order.total_cents}
    else:
        shown = {"id": str(given)} if given and not state.is_verified else None
    identity = ("verified" if state.is_verified else "locked" if state.is_locked else
                "review" if state.identity_review is not None else
                "pending" if state.identity_slots or state.deferred_request else "none")
    return {"request": request, "order": shown, "status": order.status.value if order else None,
            "delivery": order.delivery_slot if order else None, "client": customer.full_name if customer else said,
            "client_status": "confirm" if said else "set",
            "identity": identity, "executed": [a["action"] for a in audit]}
