"""Compréhension « from scratch » (configuration B, §2.7) : modèle JointNLU + règles de normalisation.

Le modèle produit intention + segments ; Python convertit les segments en valeurs canoniques
(nombres en chiffres, champ adresse / créneau / quantité). Comme Qwen, il ne fait que PROPOSER.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from voice_secretary.config import PROJECT_ROOT
from voice_secretary.nlu.base import Intent, NLUModel, NLUResult, SlotType
from voice_secretary.nlu.scratch_model import INTENTS, TAGS, collate, load_checkpoint
from voice_secretary.nlu.slot_normalize import canonical_value, infer_champ, spans_from_bio, tokenize

if TYPE_CHECKING:
    from voice_secretary.dialogue.state import DialogueState

DEFAULT_CHECKPOINT = PROJECT_ROOT / "models" / "nlu_scratch"


class ScratchNLU(NLUModel):
    name = "nlu-scratch"

    @staticmethod
    def is_ready(checkpoint: str | Path = DEFAULT_CHECKPOINT) -> bool:
        return (Path(checkpoint) / "model.pt").exists()

    def __init__(self, model_name: str | None = None, checkpoint: str | Path = DEFAULT_CHECKPOINT) -> None:
        super().__init__(model_name)
        checkpoint = Path(checkpoint)
        if not (checkpoint / "model.pt").exists():
            # le registre traduit cette erreur en repli sur le modèle pré-entraîné (service.py)
            raise FileNotFoundError(
                f"Aucun modèle entraîné dans {checkpoint}. Lancer : .venv\\Scripts\\python.exe tools\\train_nlu_scratch.py")
        self.model, self.vocab, self.meta = load_checkpoint(checkpoint)

    def predict(self, text: str) -> tuple[str, float, list[tuple[str, int, int]], list[tuple[str, int, int]]]:
        toks = tokenize(text)
        max_len = self.model.cfg.max_len
        words, chars = collate([self.vocab.encode([t for t, _, _ in toks], max_len)])
        with torch.inference_mode():
            intent_logits, tag_logits = self.model(words, chars)
        probs = intent_logits.softmax(-1)[0]
        intent = INTENTS[int(probs.argmax())]
        n = min(len(toks), max_len - 1)
        tags = [TAGS[i] for i in tag_logits[0, :n].argmax(-1).tolist()]
        return intent, float(probs.max()), toks[:n], spans_from_bio(toks[:n], tags)

    def understand(self, text: str, state: "DialogueState") -> NLUResult:
        intent, confidence, _, spans = self.predict(text)
        slots: dict[SlotType, str] = {}
        for slot_type, start, end in spans:
            value = canonical_value(slot_type, text[start:end])
            if value is not None and SlotType(slot_type) not in slots:
                slots[SlotType(slot_type)] = value
        if SlotType.NOUVELLE_VALEUR in slots and SlotType.CHAMP not in slots:
            champ = infer_champ(slots[SlotType.NOUVELLE_VALEUR])
            if champ:
                slots[SlotType.CHAMP] = champ
        raw = f"intention={intent} ({confidence:.2f}) segments={[(t, text[a:b]) for t, a, b in spans]}"
        return NLUResult(intent=Intent(intent), slots=slots, model_name=self.name,
                         confidence=confidence, raw_output=raw)
