"""État du dialogue partagé entre les tours.

Les champs de sécurité (`verified_customer_id`, `pending_action`…) ne sont modifiés que par
la politique (dialogue/policy.py), jamais par un modèle.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from voice_secretary.nlu.base import NLUResult
    from voice_secretary.orders.actions import OrderAction

MAX_VERIFICATION_FAILURES = 3


@dataclass
class Turn:
    """Un message de l'historique."""

    role: Literal["client", "assistant"]
    text: str


@dataclass(frozen=True)
class PendingAction:
    """Action reformulée au client, en attente de sa confirmation explicite (§2.3, contrôle 5)."""

    action: "OrderAction"
    customer_id: str
    created_turn: int


@dataclass
class DialogueState:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    history: list[Turn] = field(default_factory=list)

    # --- sécurité : modifiés uniquement par la politique ---
    verified_customer_id: str | None = None
    verification_failures: int = 0
    identity_slots: dict[str, str] = field(default_factory=dict)   # n° commande, nom, code postal reçus
    identity_review: tuple[str, ...] | None = None    # identité relue au client, en attente de son « oui »
    refuted_identities: list[tuple[str, ...]] = field(default_factory=list)   # déjà confirmées puis refusées
    locked_order: bool = False                        # commande bloquée par des échecs d'appels précédents
    deferred_request: "NLUResult | None" = None   # demande mise de côté en attendant l'identité
    pending_action: PendingAction | None = None
    current_order_id: int | None = None           # dernière commande vérifiée / discutée

    @property
    def is_verified(self) -> bool:
        return self.verified_customer_id is not None

    @property
    def is_locked(self) -> bool:
        """Après 3 identités confirmées par le client puis refusées, plus aucune opération sur une commande (§2.3)."""
        return self.locked_order or self.verification_failures >= MAX_VERIFICATION_FAILURES

    @property
    def turn_index(self) -> int:
        """Nombre de messages du client déjà reçus."""
        return sum(1 for t in self.history if t.role == "client")

    def add_turn(self, role: Literal["client", "assistant"], text: str) -> None:
        self.history.append(Turn(role=role, text=text))
