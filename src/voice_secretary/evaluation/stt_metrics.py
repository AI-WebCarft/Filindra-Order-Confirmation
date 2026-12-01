"""Évaluation STT (§5.2) : normalisation commune + WER / CER + exactitude des numéros.

La MÊME normalisation est appliquée aux références et aux prédictions de TOUS les modèles :
minuscules, apostrophes unifiées, ponctuation retirée, **nombres en toutes lettres**
(« 1042 » de Whisper et « mille quarante-deux » du modèle scratch doivent compter pareil).
Les accents sont conservés (ils font partie de l'orthographe française).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from voice_secretary.text.spoken import simplify_letters, spell_out, spoken_numbers

_APOSTROPHES = "’‘`´ʼ"


def normalize_for_wer(text: str) -> str:
    t = unicodedata.normalize("NFC", text or "").lower()
    for a in _APOSTROPHES:
        t = t.replace(a, "'")
    t = simplify_letters(spell_out(t))
    t = re.sub(r"[^\w' ]|_", " ", t)                # ponctuation et tirets → espace (l'apostrophe reste)
    t = re.sub(r"\s*'\s*", "' ", t)                 # « l'adresse » → « l' adresse » (jetons stables)
    return re.sub(r"\s+", " ", t).strip()


def edit_distance(ref: list, hyp: list) -> int:
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1]


@dataclass
class STTScores:
    n: int
    wer: float
    cer: float
    words_ref: int
    chars_ref: int


def score(refs: list[str], hyps: list[str]) -> STTScores:
    """WER / CER agrégés (somme des erreurs / somme des longueurs de référence), après normalisation."""
    we = wr = ce = cr = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        r, h = normalize_for_wer(ref), normalize_for_wer(hyp)
        we += edit_distance(r.split(), h.split())
        wr += len(r.split())
        ce += edit_distance(list(r.replace(" ", "")), list(h.replace(" ", "")))
        cr += len(r.replace(" ", ""))
    return STTScores(len(refs), we / max(wr, 1), ce / max(cr, 1), wr, cr)


def numbers_in(text: str) -> list[str]:
    """Nombres d'un texte, quelle que soit leur forme (chiffres ou lettres)."""
    return spoken_numbers(normalize_for_wer(text))


def number_accuracy(refs: list[str], hyps: list[str]) -> float | None:
    """Part des nombres de référence retrouvés à l'identique (chaque nombre transcrit ne compte qu'une fois)."""
    total = found = 0
    for ref, hyp in zip(refs, hyps, strict=True):
        r, h = Counter(numbers_in(ref)), Counter(numbers_in(hyp))
        total += r.total()
        found += (r & h).total()
    return found / total if total else None
