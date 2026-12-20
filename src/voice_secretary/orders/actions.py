"""Actions d'écriture sur une commande et approbation obligatoire (§2.3).

Une écriture n'est acceptée par `OrderStore.apply` que si elle est accompagnée d'une
`Approval` qui :
- porte exactement la même action ;
- atteste que TOUS les contrôles requis ont été passés (format, identité, statut,
  changement, confirmation explicite) ;
- est délivrée pour le client propriétaire de la commande.

Seule la politique (dialogue/policy.py) construit des `Approval`. Python ne permet pas
d'interdire techniquement un appel direct, mais ce contrat rend tout contournement
visible dans le code et dans les tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ActionType(str, Enum):
    CONFIRM = "confirmer"
    CANCEL = "annuler"
    MODIFY_ADDRESS = "modifier_adresse"
    MODIFY_SLOT = "modifier_creneau"
    MODIFY_QUANTITY = "modifier_quantite"


class Check(str, Enum):
    """Contrôles du §2.3 (le n° 6, traçabilité, est assuré par le stockage lui-même)."""

    FORMAT = "format"
    IDENTITY = "identite"
    STATUS = "statut"
    CHANGE = "changement"
    CONFIRMATION = "confirmation"


REQUIRED_CHECKS: frozenset[Check] = frozenset(Check)


@dataclass(frozen=True)
class OrderAction:
    order_id: int
    action_type: ActionType
    new_value: str | None = None   # adresse, clé de créneau ou quantité (texte)
    item_no: int | None = None     # pour MODIFY_QUANTITY


@dataclass(frozen=True)
class Approval:
    action: OrderAction
    customer_id: str
    checks: frozenset[Check]
    session_id: str
    turn: int
    model_name: str = ""
    notes: tuple[str, ...] = field(default=())


class UnauthorizedWriteError(PermissionError):
    """Tentative d'écriture sans approbation complète."""


class ConcurrentChangeError(UnauthorizedWriteError):
    """La commande a changé entre la vérification et l'écriture (autre appel simultané) : rien n'a été écrit."""
