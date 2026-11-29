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
