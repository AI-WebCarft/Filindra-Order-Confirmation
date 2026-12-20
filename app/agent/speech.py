"""Texte affiché → texte prononçable par MMS, et phrases à synthétiser une par une.

Le vocabulaire de facebook/mms-tts-fra ne contient ni chiffres, ni « w », ni symboles : ces caractères sont supprimés
sans avertissement. « commande 1042, 79,00 € » serait donc lu « commande » : tout est écrit en lettres avant la synthèse.
"""

from __future__ import annotations

import re

from voice_secretary.text.spoken import spell_out
from voice_secretary.tts.mms_tts import split_sentences

_ALPHABET = set(" '-abcdefghijklmnopqrstuvxyzàâçèéêëîïôùûüœ")
_LETTERS = {"a": "a", "b": "bé", "c": "cé", "d": "dé", "e": "e", "f": "effe", "g": "gé", "h": "hache", "i": "i", "j": "ji",
            "k": "ka", "l": "elle", "m": "emme", "n": "enne", "o": "o", "p": "pé", "q": "ku", "r": "erre", "s": "esse",
            "t": "té", "u": "u", "v": "vé", "w": "double vé", "x": "ixe", "y": "i grec", "z": "zède"}
_ROMAN = {"II": "deux", "III": "trois", "IV": "quatre", "VI": "six", "VII": "sept", "VIII": "huit", "IX": "neuf",
          "XIV": "quatorze", "XV": "quinze", "XVI": "seize"}
_SOUNDS = {"webcam": "ouèbcam", "bluetooth": "bloutousse", "wi-fi": "oui fi", "wifi": "oui fi", "web": "ouèb"}
_SHORT = 14          # « Merci. » est joint à la phrase suivante : MMS prononce mal un mot isolé


def _money(m: re.Match) -> str:
    whole, cents = m[1], m[2]
    unit = "euro" if int(whole) < 2 else "euros"
    return f"{whole} {unit}" + (f" {int(cents)}" if cents and int(cents) else "")


def _acronym(m: re.Match) -> str:
    return _ROMAN.get(m[0]) or " ".join(_LETTERS[c] for c in m[0].lower())


def speakable(text: str, punctuation: bool = False) -> str:
    """Phrase en minuscules, sans chiffre ni symbole, avec la même information que le texte affiché.

    `punctuation` : modèle qui lit la ponctuation et les majuscules (Pocket TTS, voix Estelle) ; elles sont gardées pour
    l'intonation et les pauses. Les chiffres sont écrits en lettres dans les deux cas : mêmes mots que le texte affiché."""
    if punctuation:
        return _with_punctuation(text)
    t = re.sub(r"[’`]", "'", text)
    t = re.sub(r"\b(\d+)(?:[.,](\d{2}))? ?(?:€|euros?\b)", _money, t)
    t = re.sub(r"\bMohammed V\b", "Mohammed cinq", t)
    t = re.sub(r"\b[A-Z]{2,5}\b", _acronym, t)
    t = re.sub(r"(?<=\w)-([A-Z])\b", lambda m: " " + _LETTERS[m[1].lower()], t)            # USB-C
    t = t.replace("×", " fois ").lower()
    for word, sound in _SOUNDS.items():
        t = re.sub(rf"\b{word}\b", sound, t)
    t = re.sub(r"\b1 (?=exemplaire|article|essai|jour)", "un ", t)
    t = spell_out(t).replace("w", "ou")
    t = re.sub(r"[.,;:!?…«»()\"/]+", " ", t)                # la ponctuation n'existe pas pour ce modèle
    t = "".join(c if c in _ALPHABET else " " for c in t)
    return re.sub(r"\s+", " ", t).strip(" -'")


def sentences(text: str) -> list[str]:
    """Phrases dans l'ordre ; la première est courte, la voix commence donc plus tôt."""
    out: list[str] = []
    for s in split_sentences(text):
        if out and len(out[-1]) < _SHORT:
            out[-1] = f"{out[-1]} {s}"
        else:
            out.append(s)
    return [s for s in out if speakable(s)]


def _with_punctuation(text: str) -> str:
    t = re.sub(r"[’`]", "'", text).replace("\n", " ")
    t = re.sub(r"\b(\d+)(?:[.,](\d{2}))? ?(?:€|euros?\b)", _money, t)
    t = re.sub(r"\bMohammed V\b", "Mohammed cinq", t)
    t = re.sub(r"\b(?!(?:II|III|IV|VI|VII|VIII|IX|XIV|XV|XVI)\b)[A-Z]{2,5}\b", _acronym, t)
    t = re.sub(r"(?<=\w)-([A-Z])\b", lambda m: " " + _LETTERS[m[1].lower()], t)
    t = t.replace("×", " fois ")
    for word, sound in _SOUNDS.items():
        t = re.sub(rf"(?i)\b{word}\b", sound, t)
    t = re.sub(r"\b1 (?=exemplaire|article|essai|jour)", "un ", t)
    t = spell_out(t)
    t = re.sub(r"([!?.])\1+", r"\1", t)                     # « Bonjour !!! » : une seule exclamation, dite une fois
    t = re.sub(r"[«»()\"/]+", " ", t)
    t = re.sub(r"\s+([,.;:!?…])", r"\1", t)
    return re.sub(r"\s+", " ", t).strip(" -'")
