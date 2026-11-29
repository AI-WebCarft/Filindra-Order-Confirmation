"""Tokenisation et normalisation des valeurs de slots (corpus NLU et NLU scratch).

Le NLU scratch repère des SEGMENTS de texte (étiquettes BIO) ; ces fonctions transforment
le segment en valeur canonique (« mille quarante-deux » → « 1042 », « l'horaire de livraison »
→ « créneau »). Ce sont des règles Python déterministes et documentées, appliquées après le
modèle ; elles ne prennent aucune décision métier (c'est le rôle de la politique).
"""

from __future__ import annotations

import re

from voice_secretary.text.normalize import fold, normalize_spoken_numbers
from voice_secretary.text.numbers import words_to_int

_TOKEN_RE = re.compile(r"\d+|[^\W\d_]+|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[tuple[str, int, int]]:
    """(jeton, début, fin) : nombres, mots (lettres), ponctuation. « l'adresse » → l / ' / adresse."""
    return [(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def bio_tags(text: str, spans: list[tuple[str, int, int]]) -> tuple[list[str], list[str]]:
    """Jetons et étiquettes BIO à partir de segments (type, début, fin) en caractères."""
    toks = tokenize(text)
    tags = ["O"] * len(toks)
    for slot_type, start, end in spans:
        inside = [i for i, (_, s, e) in enumerate(toks) if s < end and e > start]
        for k, i in enumerate(inside):
            tags[i] = ("B-" if k == 0 else "I-") + slot_type
    return [t for t, _, _ in toks], tags


def spans_from_bio(tokens: list[tuple[str, int, int]], tags: list[str]) -> list[tuple[str, int, int]]:
    """Inverse de `bio_tags` : segments (type, début, fin). Un I- isolé ouvre un segment (tolérance)."""
    spans: list[tuple[str, int, int]] = []
    current: list | None = None
    for (_, s, e), tag in zip(tokens, tags):
        if tag.startswith("B-") or (tag.startswith("I-") and (current is None or current[0] != tag[2:])):
            if current:
                spans.append(tuple(current))
            current = [tag[2:], s, e]
        elif tag.startswith("I-") and current is not None:
            current[2] = e
        else:
            if current:
                spans.append(tuple(current))
            current = None
    if current:
        spans.append(tuple(current))
    return spans


# ---------------------------------------------------------------------- valeurs canoniques
def _number(text: str) -> int | None:
    # même règle que la chaîne vocale : « 2000 559 » (deux mille cinq cent cinquante-neuf) → 2559,
    # « 1 042 » → 1042 (regroupement des milliers), « 20 250 » → 20250
    merged = normalize_spoken_numbers(text.replace("#", " ").strip())
    digits = re.sub(r"[\s.\-]", "", merged)
    if digits.isdigit():
        return int(digits)
    return words_to_int(text)


def canonical_numero(text: str) -> str | None:
    n = _number(text)
    return str(n) if n is not None else None


def canonical_code_postal(text: str) -> str | None:
    digits = re.sub(r"[\s.\-]", "", normalize_spoken_numbers(text.strip()))
    if digits.isdigit():
        return digits
    n = words_to_int(text)
    return f"{n:05d}" if n is not None and n < 100_000 else None


_CHAMP = {
    "adresse": ("adresse",),
    "créneau": ("creneau", "horaire", "heure", "jour de livraison", "moment de livraison"),
    "quantité": ("quantite", "nombre"),
}


def canonical_champ(text: str) -> str | None:
    f = fold(text)
    for canon, keys in _CHAMP.items():
        if any(k in f for k in keys):
            return canon
    return None


_CRENEAU_WORDS = ("matin", "apres midi", "aprem", "soir", "soiree")


def infer_champ(nouvelle_valeur: str) -> str | None:
    """Champ déduit d'une nouvelle valeur quand le client ne l'a pas nommé
    (« livrez-moi le matin » → créneau ; « 12 rue … 75011 Paris » → adresse ; « trois » → quantité)."""
    f = fold(nouvelle_valeur)
    if any(w in f for w in _CRENEAU_WORDS):
        return "créneau"
    if re.search(r"\b\d{5}\b", nouvelle_valeur) and re.search(r"[^\W\d_]{3,}", nouvelle_valeur):
        return "adresse"
    n = _number(nouvelle_valeur)
    if n is not None and 0 < n <= 99:
        return "quantité"
    return None


def canonical_value(slot_type: str, text: str) -> str | None:
    """Valeur canonique d'un segment ; None si le segment est inexploitable (il sera ignoré)."""
    text = text.strip(" ,.;:!?'\"")
    if not text:
        return None
    if slot_type == "numero_commande":
        return canonical_numero(text)
    if slot_type == "code_postal":
        return canonical_code_postal(text)
    if slot_type == "champ":
        return canonical_champ(text)
    return text
