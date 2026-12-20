"""Matrice des transitions autorisées (§2.3) – source unique, utilisée par la politique ET le stockage."""

from __future__ import annotations

from dataclasses import dataclass

from voice_secretary.orders.actions import ActionType
from voice_secretary.orders.models import OrderStatus

S, A = OrderStatus, ActionType


@dataclass(frozen=True)
class RuleResult:
    allowed: bool
    reason: str = ""        # code machine du refus, ex. "deja_expediee"
    alternative: str = ""   # code de l'alternative proposée, ex. "retour"


_ALLOWED: dict[OrderStatus, frozenset[ActionType]] = {
    S.EN_ATTENTE: frozenset({A.CONFIRM, A.CANCEL, A.MODIFY_ADDRESS, A.MODIFY_SLOT, A.MODIFY_QUANTITY}),
    S.CONFIRMEE: frozenset({A.CANCEL, A.MODIFY_ADDRESS, A.MODIFY_SLOT}),
    S.EXPEDIEE: frozenset(),
    S.LIVREE: frozenset(),
    S.ANNULEE: frozenset(),
}

# Raisons précises des refus, pour une réponse utile au client
_REFUSALS: dict[tuple[OrderStatus, ActionType], RuleResult] = {
    (S.CONFIRMEE, A.CONFIRM): RuleResult(False, "deja_confirmee"),
    (S.CONFIRMEE, A.MODIFY_QUANTITY): RuleResult(False, "quantite_apres_confirmation", "annuler_puis_recommander"),
    (S.EXPEDIEE, A.CONFIRM): RuleResult(False, "deja_expediee"),
    (S.EXPEDIEE, A.CANCEL): RuleResult(False, "deja_expediee", "retour"),
    (S.LIVREE, A.CONFIRM): RuleResult(False, "deja_livree"),
    (S.LIVREE, A.CANCEL): RuleResult(False, "deja_livree", "retour_30_jours"),
    (S.ANNULEE, A.CONFIRM): RuleResult(False, "commande_annulee"),
    (S.ANNULEE, A.CANCEL): RuleResult(False, "deja_annulee"),
}


def check_transition(status: OrderStatus, action: ActionType) -> RuleResult:
    if action in _ALLOWED[status]:
        return RuleResult(True)
    if (status, action) in _REFUSALS:
        return _REFUSALS[(status, action)]
    # modifications sur commande expédiée / livrée / annulée
    reason = {
        S.EXPEDIEE: "deja_expediee",
        S.LIVREE: "deja_livree",
        S.ANNULEE: "commande_annulee",
    }.get(status, "non_autorise")
    return RuleResult(False, reason)


MODIFICATIONS = (A.MODIFY_ADDRESS, A.MODIFY_SLOT, A.MODIFY_QUANTITY)


def available_actions(status: OrderStatus) -> frozenset[ActionType]:
    """Actions encore possibles sur une commande dans ce statut : la seule source pour ce que l'agente propose."""
    return _ALLOWED[status]


def resulting_status(action: ActionType) -> OrderStatus | None:
    """Nouveau statut après l'action, ou None si le statut ne change pas."""
    return {A.CONFIRM: S.CONFIRMEE, A.CANCEL: S.ANNULEE}.get(action)
