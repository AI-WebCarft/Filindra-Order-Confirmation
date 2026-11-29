"""Règles du §2.8 (TTS scratch) sous forme exécutable : budget GPU par phase, jalons, replis OBLIGATOIRES.

Le notebook 06 appelle `next_action()` à chaque checkpoint : la décision ne dépend pas de la mémoire
de la personne qui surveille l'entraînement. L'état est sauvegardé en JSON (sur Drive) pour survivre
aux coupures de session Colab.

Budget (architecture v5, §2.8) – 20 h d'entraînement pour TOUTE l'expérience TTS :
- VITS : 20 h max (M0 compris). M0 non atteint à 3 h → corriger le pipeline ; à 5 h → Repli 1.
  M2 non atteint à 10 h → Repli 1.
- Repli 1 : 6 h max ; pas intelligible → Repli 2.
- Repli 2 : 4 h max ; fin de l'expérience.
- Évaluation : 2 h à part. Plafond absolu : 22 h.
- Date limite : arrêt et évaluation du meilleur checkpoint existant, quel que soit l'état.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import date
from enum import Enum
from pathlib import Path

MAX_VITS_H, M0_FIX_H, M0_FAIL_H, M2_DEADLINE_H = 20.0, 3.0, 5.0, 10.0
MAX_REPLI1_H, MAX_REPLI2_H, MAX_EVAL_H = 6.0, 4.0, 2.0
TRAINING_BUDGET_H = 20.0


class Phase(str, Enum):
    VITS = "vits"
    REPLI1 = "repli1"
    REPLI2 = "repli2"
    DONE = "termine"


class Action(str, Enum):
    CONTINUE = "continuer"
    FIX_PIPELINE = "corriger_pipeline"          # M0 non atteint à 3 h : vérifier les données avant tout
    SWITCH_REPLI1 = "passer_repli1"
    SWITCH_REPLI2 = "passer_repli2"
    STOP_EVALUATE = "arreter_et_evaluer"        # évaluer le meilleur checkpoint existant


@dataclass
class TTSExperiment:
    deadline: str                               # date ISO, OBLIGATOIRE (fixée par l'équipe)
    phase: Phase = Phase.VITS
    hours: dict[str, float] = field(default_factory=lambda: {"vits": 0.0, "repli1": 0.0, "repli2": 0.0, "eval": 0.0})
    milestones: list[str] = field(default_factory=list)     # "M0", "M1", "M2", "M3", "R1_intelligible"
    log: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        date.fromisoformat(self.deadline)       # lève une erreur si la date est absente ou invalide
        self.phase = Phase(self.phase)

    # ------------------------------------------------------------------ enregistrement
    def add_hours(self, hours: float, phase: str | None = None) -> None:
        key = phase or self.phase.value
        self.hours[key] = round(self.hours[key] + hours, 4)

    def reach(self, milestone: str) -> None:
        if milestone not in self.milestones:
            self.milestones.append(milestone)

    @property
    def training_hours(self) -> float:
        return self.hours["vits"] + self.hours["repli1"] + self.hours["repli2"]

    # ------------------------------------------------------------------ décision
    def next_action(self, today: date | None = None) -> tuple[Action, str]:
        today = today or date.today()
        if self.phase is Phase.DONE:
            return Action.STOP_EVALUATE, "expérience terminée"
        if today >= date.fromisoformat(self.deadline):
            return Action.STOP_EVALUATE, "date limite atteinte"
        if self.training_hours >= TRAINING_BUDGET_H:
            return Action.STOP_EVALUATE, "budget total de 20 h atteint"

        if self.phase is Phase.VITS:
            h = self.hours["vits"]
            if "M3" in self.milestones:
                return Action.STOP_EVALUATE, "M3 atteint"
            if h >= MAX_VITS_H:
                return Action.STOP_EVALUATE, "plafond VITS de 20 h atteint"
            if "M0" not in self.milestones:
                if h >= M0_FAIL_H:
                    return Action.SWITCH_REPLI1, "M0 non atteint après 5 h"
                if h >= M0_FIX_H:
                    return Action.FIX_PIPELINE, "M0 non atteint après 3 h : corriger le pipeline de données"
            elif "M2" not in self.milestones and h >= M2_DEADLINE_H:
                return Action.SWITCH_REPLI1, "M2 non atteint à 10 h (mi-budget)"
            return Action.CONTINUE, "VITS en cours"

        if self.phase is Phase.REPLI1:
            if "R1_intelligible" in self.milestones:
                return Action.STOP_EVALUATE, "Repli 1 intelligible"
            if self.hours["repli1"] >= MAX_REPLI1_H:
                return Action.SWITCH_REPLI2, "Repli 1 non intelligible après 6 h"
            return Action.CONTINUE, "Repli 1 en cours"

        if self.hours["repli2"] >= MAX_REPLI2_H:
            return Action.STOP_EVALUATE, "plafond du Repli 2 (4 h) atteint"
        return Action.CONTINUE, "Repli 2 en cours"

    def apply(self, action: Action, reason: str) -> None:
        """Applique une décision de changement de phase (obligatoire, pas de prolongation)."""
        transitions = {Action.SWITCH_REPLI1: Phase.REPLI1, Action.SWITCH_REPLI2: Phase.REPLI2,
                       Action.STOP_EVALUATE: Phase.DONE}
        if action in transitions:
            self.log.append({"de": self.phase.value, "vers": transitions[action].value, "raison": reason,
                             "heures": dict(self.hours)})
            self.phase = transitions[action]

    def eval_budget_left(self) -> float:
        return max(0.0, MAX_EVAL_H - self.hours["eval"])

    # ------------------------------------------------------------------ persistance
    def save(self, path: str | Path) -> None:
        d = asdict(self)
        d["phase"] = self.phase.value
        Path(path).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "TTSExperiment":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))
