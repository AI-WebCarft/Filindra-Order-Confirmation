"""Écriture → forme parlée (français), pour comparer équitablement les STT (§5.2).

« 1 400 », « 1400 » et « mille quatre cents » doivent compter pareil ; de même « 1er »/« premier », « 8 % »/« huit
pour cent ». N'est utilisé que pour l'apprentissage et l'évaluation du STT : le dialogue et le NLU n'en dépendent pas.
"""

from __future__ import annotations

import re
import unicodedata

from voice_secretary.text.numbers import int_to_words, words_to_int

_KEEP = set("àâäæçéèêëîïôöœùûüÿ")
_PLAIN = {"ł": "l", "ø": "o", "đ": "d", "ð": "d", "ß": "ss", "ı": "i", "þ": "th", "ŋ": "n"}
_UNITS = {"km": "kilomètres", "cm": "centimètres", "mm": "millimètres", "m": "mètres", "kg": "kilogrammes"}
_MONEY = {"€": "euros", "$": "dollars", "£": "livres"}
_NUM = r"\d+(?:[.,]\d+)?"


def simplify_letters(t: str) -> str:
    """Lettres étrangères au français → lettre de base (« são » → « sao ») ; accents français conservés."""
    out = []
    for c in unicodedata.normalize("NFC", t):
        if c in _KEEP or c.isascii():
            out.append(c)
        elif c in _PLAIN:
            out.append(_PLAIN[c])
        else:
            base = "".join(x for x in unicodedata.normalize("NFKD", c) if not unicodedata.combining(x))
            out.append(base if base.isascii() else c)
    return "".join(out)


def cardinal(digits: str) -> str:
    """« 1400 » → « mille quatre cents » ; zéros de tête prononcés (« 05 ») ; au-delà de 10¹², chiffre à chiffre."""
    zeros = len(digits) - len(digits.lstrip("0"))
    rest = digits[zeros:]
    if not rest:
        return " ".join(["zéro"] * zeros)
    if len(rest) > 12:
        return " ".join(int_to_words(int(c)) for c in digits)
    n, words = int(rest), ["zéro"] * zeros
    for size, name in ((10**9, "milliard"), (10**6, "million")):
        q, n = divmod(n, size)
        if q:
            words += [int_to_words(q), name + ("s" if q > 1 else "")]
    if n:
        words.append(int_to_words(n))
    return " ".join(words).replace("-", " ")


def ordinal(digits: str) -> str:
    words = cardinal(digits).split()
    last = words[-1]
    if last in ("vingts", "cents", "millions", "milliards"):
        last = last[:-1]
    words[-1] = {"cinq": "cinqu", "neuf": "neuv"}.get(last, last[:-1] if last.endswith("e") else last) + "ième"
    return " ".join(words)


def _hour(m: re.Match) -> str:
    h, mn = int(m[1]), m[2] if m.lastindex and m.lastindex >= 2 else None
    out = "une heure" if h == 1 else f"{h} heures"
    return f" {out} " + (f"{int(mn)} " if mn and int(mn) else "")


def spell_out(t: str) -> str:
    """Texte en minuscules → même texte sans chiffres ni symboles d'unité."""
    t = re.sub(r"[    ]", " ", t)
    t = t.replace("ᵉʳ", "er").replace("ᵉ", "e")
    t = re.sub(r"(?<![\d.,])(?<!\d )\d{1,3}(?: \d{3})+(?! ?\d)", lambda m: m.group().replace(" ", ""), t)   # milliers
    t = re.sub(r"\b([1-9]\d*000) (\d{1,3})\b(?! ?\d)",                                        # « 1000 42 » (Whisper)
               lambda m: str(int(m[1]) + int(m[2])) if m[2][0] != "0" else m.group(), t)
    t = re.sub(r"\bn ?[°º] ?(?=\d)", "numéro ", t)
    t = re.sub(rf"([€$£]) ?({_NUM})", lambda m: f"{m[2]} {_MONEY[m[1]]} ", t)
    t = re.sub(r"\b1(?:er|ers)\b", "premier", t)
    t = re.sub(r"\b1(?:re|ère|ere|res|ères)\b", "première", t)
    t = re.sub(r"\b2(nde?)s?\b", lambda m: "second" + ("e" if m[1] == "nde" else ""), t)
    t = re.sub(r"\b(\d+) ?(?:ièmes?|èmes?|emes?)\b|\b(\d+)es?\b", lambda m: ordinal(m[1] or m[2]), t)
    t = re.sub(r"\b([01]?\d|2[0-4]) ?h ?([0-5]\d)(?!\d)", _hour, t)
    t = re.sub(r"\b([01]?\d|2[0-4]) ?h\b(?!')", _hour, t)
    t = re.sub(r"(?<![\d:])([01]?\d|2[0-4]):([0-5]\d)(?![\d:])", _hour, t)
    t = re.sub(r"(?<=\d) ?km ?/ ?h\b", " kilomètres heure ", t)
    t = re.sub(r"(?<=\d) ?(km|cm|mm|m) ?([²³])",
               lambda m: f" {_UNITS[m[1]]} {'carrés' if m[2] == '²' else 'cubes'} ", t)
    t = re.sub(r"\b(km|cm|mm|m)([²³])",
               lambda m: f"{_UNITS[m[1]]} {'carrés' if m[2] == '²' else 'cubes'} ", t)
    t = re.sub(r"(?<=\d) ?(km|cm|mm|kg)\b", lambda m: f" {_UNITS[m[1]]} ", t)
    t = re.sub(r"(?<=\d) ?[°º] ?c\b", " degrés celsius ", t)
    t = t.replace("%", " pour cent ").replace("°", " degrés ").replace("²", " carrés ").replace("³", " cubes ")
    for s, w in _MONEY.items():
        t = t.replace(s, f" {w} ")
    t = re.sub(r"(\d)[.,](\d)", r"\1 virgule \2", t)
    return re.sub(r"\d+", lambda m: f" {cardinal(m.group())} ", t)


# ------------------------------------------------------------------ nombres d'un texte déjà en forme parlée
_WORDS = ("zéro un une deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize vingt "
          "vingts trente quarante cinquante soixante cent cents mille million millions milliard milliards").split()
_CANON = {"vingts": "vingt", "cents": "cent", "une": "un", "millions": "million", "milliards": "milliard"}


def spoken_numbers(spoken: str) -> list[str]:
    """Nombres d'un texte en forme parlée : « 1042 » si la valeur est sans ambiguïté, sinon les mots eux-mêmes."""
    tokens, spans, cur = spoken.replace("pour cent", "%").replace("'", " ").split(), [], []
    for i, w in enumerate([*tokens, "|"]):
        if w in _WORDS:
            cur.append(_CANON.get(w, w))
        elif not (w == "et" and cur and i + 1 < len(tokens) and tokens[i + 1] in ("un", "une", "onze")
                  and cur[-1] in ("vingt", "trente", "quarante", "cinquante", "soixante")):
            if cur and cur != ["un"]:                   # « un » seul : article, pas un nombre
                spans.append(cur)
            cur = []
    out = []
    for s in spans:
        zeros = next((i for i, w in enumerate(s) if w != "zéro"), len(s))
        value = words_to_int(" ".join(s[zeros:])) if s[zeros:] and not {"million", "milliard"} & set(s) else None
        back = [_CANON.get(w, w) for w in int_to_words(value).split("-") if w != "et"] if value and value < 10**6 else None
        out.append("0" * zeros + str(value) if back == s[zeros:] else "0" * zeros if zeros == len(s) else " ".join(s))
    return out
