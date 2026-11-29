"""FAQ de la boutique fictive : recherche par mots-clés (lecture seule)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from voice_secretary.text.normalize import fold


@dataclass(frozen=True)
class FAQEntry:
    entry_id: str
    keywords: tuple[str, ...]
    answer: str


class FAQ:
    def __init__(self, entries: list[FAQEntry]) -> None:
        if not entries:
            raise ValueError("La FAQ est vide.")
        self.entries = entries

    @classmethod
    def from_json(cls, path: str | Path) -> "FAQ":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([
            # dédoublonnage après normalisation (« délai » et « delai » ne comptent qu'une fois)
            FAQEntry(e["id"], tuple(dict.fromkeys(fold(k) for k in e["keywords"])), e["answer"])
            for e in data["entries"]
        ])

    def answer(self, question: str) -> FAQEntry | None:
        """Entrée dont les mots-clés apparaissent le plus dans la question ; None si aucun."""
        text = f" {fold(question)} "
        if not text.strip():
            return None
        best, best_score = None, 0
        for entry in self.entries:
            # mot-clé cherché comme mot entier ou début de mot ("rembourse" ⊂ "remboursement")
            score = sum(len(k) for k in entry.keywords if f" {k}" in text)
            if score > best_score:
                best, best_score = entry, score
        return best
