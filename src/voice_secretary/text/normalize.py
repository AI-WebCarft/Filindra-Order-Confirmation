"""Normalisation de texte partagée (comparaisons tolérantes aux accents et à la casse)."""

from __future__ import annotations

import re
import unicodedata


def fold(text: str) -> str:
    """Minuscules, sans accents, apostrophes/tirets → espaces, espaces multiples réduits.

    >>> fold("  Élodie  LEFÈVRE-d'Arc ")
    'elodie lefevre d arc'
    """
    decomposed = unicodedata.normalize("NFKD", text or "")
    no_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    lowered = no_accents.lower()
    lowered = re.sub(r"[’'`\-_.,;:!?]", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


_SPACED_NUMBER = re.compile(r"\b\d+(?: \d+)+\b")


def _merge_number_groups(match: re.Match) -> str:
    groups = match.group(0).split(" ")
    merged = groups[0]
    for g in groups[1:]:
        head = int(merged)
        if head >= 1000 and head % 1000 == 0 and int(g) < 1000 and len(g) <= 3 and not g.startswith("0"):
            merged = str(head + int(g))          # « 1000 42 » (mille quarante-deux) → 1042
        else:
            merged = merged + g                  # « 20 250 » (code postal dicté) → 20250
    return merged


def normalize_spoken_numbers(text: str) -> str:
    """Recolle les nombres que le STT découpe à l'oral.

    Appliqué de la même façon à TOUS les modèles STT avant le dialogue (comparaison équitable).

    >>> normalize_spoken_numbers("la commande 1000 42 code postal 20 250")
    'la commande 1042 code postal 20250'
    """
    return _SPACED_NUMBER.sub(_merge_number_groups, text or "")
