"""Interface commune de la compréhension (Qwen génératif ou NLU scratch) – §2.2, §2.4, §2.7.

Un modèle de compréhension ne fait que PROPOSER une intention et des slots.
Il n'a aucun accès à la base de commandes : c'est le gestionnaire de dialogue (Python)
qui valide et exécute (§2.3).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from voice_secretary.dialogue.state import DialogueState


class Intent(str, Enum):
    """Liste FERMÉE des intentions (§2.4)."""

    SALUTATION = "salutation"
    FOURNIR_IDENTITE = "fournir_identite"
    STATUT_COMMANDE = "statut_commande"
    CONFIRMER_COMMANDE = "confirmer_commande"
    ANNULER_COMMANDE = "annuler_commande"
    MODIFIER_COMMANDE = "modifier_commande"
    QUESTION_FAQ = "question_faq"
    AFFIRMER = "affirmer"
    NIER = "nier"
    AU_REVOIR = "au_revoir"
    HORS_SUJET = "hors_sujet"


class SlotType(str, Enum):
    """Liste FERMÉE des types de slots (§2.4)."""

    NUMERO_COMMANDE = "numero_commande"
    NOM = "nom"
    CODE_POSTAL = "code_postal"
    MOTIF = "motif"
    CHAMP = "champ"
    NOUVELLE_VALEUR = "nouvelle_valeur"
    ARTICLE = "article"   # article visé par une modification de quantité (§2.3, contrôle 4)
    SUJET = "sujet"


@dataclass(frozen=True)
class NLUResult:
    """Proposition d'un modèle de compréhension. Elle sera validée par le schéma strict (étape 2)."""

    intent: Intent
    slots: dict[SlotType, str] = field(default_factory=dict)
    model_name: str = ""
    confidence: float | None = None      # disponible pour le NLU scratch (softmax)
    raw_output: str | None = None        # sortie brute (ex. JSON généré par Qwen), pour le journal


class NLUModel(ABC):
    """Tout modèle de compréhension implémente cette interface."""

    name: str = "nlu-abstract"

    def __init__(self, model_name: str | None = None) -> None:
        if model_name:
            self.name = model_name

    @abstractmethod
    def understand(self, text: str, state: "DialogueState") -> NLUResult:
        """Analyse le texte du client dans le contexte du dialogue et propose intention + slots."""
