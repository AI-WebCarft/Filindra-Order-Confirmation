"""État du dialogue partagé entre les tours.

Étape 0 : structure minimale, nécessaire aux interfaces. Les règles de sécurité
(vérification d'identité, action en attente, confirmation) arrivent aux étapes 1 et 2 (§2.3).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class Turn:
    """Un message de l'historique."""

    role: Literal["client", "assistant"]
    text: str


@dataclass
class DialogueState:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    history: list[Turn] = field(default_factory=list)
    verified_customer_id: str | None = None   # rempli uniquement par Python après vérification
    verification_failures: int = 0

    @property
    def is_verified(self) -> bool:
        return self.verified_customer_id is not None

    @property
    def turn_index(self) -> int:
        """Nombre de messages du client déjà reçus."""
        return sum(1 for t in self.history if t.role == "client")

    def add_turn(self, role: Literal["client", "assistant"], text: str) -> None:
        self.history.append(Turn(role=role, text=text))
