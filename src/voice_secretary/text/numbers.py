"""Nombres français : chiffres ↔ lettres (0 à 999 999).

Utilisé pour :
- générer le corpus NLU avec des numéros « en toutes lettres » (sortie réaliste d'un STT) ;
- normaliser références et transcriptions STT avant le calcul du WER (§5.2 : « nombres convertis
  en toutes lettres », sinon « 1042 » et « mille quarante-deux » compteraient comme une erreur) ;
- convertir en chiffres les numéros reconnus en lettres par le NLU scratch.
"""

from __future__ import annotations

import re

from voice_secretary.text.normalize import fold

_UNITS = ["zéro", "un", "deux", "trois", "quatre", "cinq", "six", "sept", "huit", "neuf", "dix",
          "onze", "douze", "treize", "quatorze", "quinze", "seize"]
_TENS = {20: "vingt", 30: "trente", 40: "quarante", 50: "cinquante", 60: "soixante"}


def _below_100(n: int) -> str:
    if n <= 16:
        return _UNITS[n]
    if n < 20:
        return "dix-" + _UNITS[n - 10]
    if n < 70:
        tens, unit = divmod(n, 10)
        base = _TENS[tens * 10]
        if unit == 0:
            return base
        return f"{base}-et-un" if unit == 1 else f"{base}-{_UNITS[unit]}"
    if n < 80:                         # 70-79 : soixante-dix…
        return "soixante-et-onze" if n == 71 else "soixante-" + _below_100(n - 60)
    if n == 80:
        return "quatre-vingts"
    return "quatre-vingt-" + _below_100(n - 80)   # 81-99


def _below_1000(n: int) -> str:
    hundreds, rest = divmod(n, 100)
    if hundreds == 0:
        return _below_100(rest)
    head = "cent" if hundreds == 1 else f"{_UNITS[hundreds]}-cent"
    if rest == 0:
        return head + ("s" if hundreds > 1 else "")
    return f"{head}-{_below_100(rest)}"


def int_to_words(n: int) -> str:
    """Orthographe rectifiée de 1990 (traits d'union partout) : 1042 → « mille-quarante-deux »."""
    if not 0 <= n <= 999_999:
        raise ValueError(f"Hors plage : {n}")
    if n < 1000:
        return _below_1000(n)
    thousands, rest = divmod(n, 1000)
    head = "mille" if thousands == 1 else f"{_below_1000(thousands)}-mille"
    head = head.replace("cents-mille", "cent-mille").replace("quatre-vingts-mille", "quatre-vingt-mille")
    return head if rest == 0 else f"{head}-{_below_1000(rest)}"


# ---------------------------------------------------------------------- lettres → chiffres
_WORD_VALUES = {fold(w): i for i, w in enumerate(_UNITS)}
_WORD_VALUES.update({fold(w): v for v, w in _TENS.items()})
_WORD_VALUES.update({"vingts": 20, "cent": 100, "cents": 100, "mille": 1000, "milles": 1000, "et": 0})
NUMBER_WORDS = frozenset(_WORD_VALUES) - {"et"}


def words_to_int(text: str) -> int | None:
    """« mille quarante-deux » → 1042 ; « quatre-vingt-dix-sept » → 97. None si ce n'est pas un nombre."""
    tokens = [t for t in fold(text).replace("-", " ").split() if t]
    if not tokens or any(t not in _WORD_VALUES for t in tokens) or all(t == "et" for t in tokens):
        return None
    total, current, prev = 0, 0, None
    for t in tokens:
        v = _WORD_VALUES[t]
        if t == "et":
            continue
        if v == 1000:
            total += (current or 1) * 1000
            current = 0
        elif v == 100:
            current = (current or 1) * 100
        elif v == 20 and prev == "quatre":        # quatre-vingt(s)
            current = current - 4 + 80
        elif v in (10, 11, 12, 13, 14, 15, 16) and prev in ("soixante", "vingt", "vingts") and current % 100 in (60, 80):
            current += v                           # soixante-dix, quatre-vingt-onze…
        else:
            current += v
        prev = t
    return total + current


_NUMBER_SPAN = re.compile(
    r"\b(?:" + "|".join(sorted((re.escape(w) for w in NUMBER_WORDS), key=len, reverse=True)) + r")"
    r"(?:[\s-]+(?:et[\s-]+)?(?:" + "|".join(sorted((re.escape(w) for w in NUMBER_WORDS), key=len, reverse=True)) + r"))*\b"
)


def digits_to_words(text: str) -> str:
    """Remplace chaque nombre écrit en chiffres par sa forme en lettres (normalisation du WER)."""
    return re.sub(r"\d+", lambda m: int_to_words(int(m.group())) if int(m.group()) <= 999_999 else m.group(),
                  text)


def words_to_digits(text: str) -> str:
    """Remplace les nombres écrits en lettres (texte normalisé par `fold`) par des chiffres."""
    folded = fold(text)

    def repl(m: re.Match) -> str:
        value = words_to_int(m.group())
        return str(value) if value is not None else m.group()

    return _NUMBER_SPAN.sub(repl, folded)
