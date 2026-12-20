"""Ce que la phrase du client contient vraiment : nombres, nom, adresse, créneau, « oui » explicite.

Extraction déterministe, indépendante des modèles. Elle sert à CONTRÔLER la proposition du NLU : une valeur absente
de la phrase n'est pas retenue, une action sans mots qui la demandent n'est pas lancée.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from voice_secretary.text.normalize import fold, normalize_spoken_numbers
from voice_secretary.text.numbers import NUMBER_WORDS, int_to_words, words_to_int

_DIGIT_WORDS = {"zero": 0, "un": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7, "huit": 8, "neuf": 9}
_CANON = {"vingts": "vingt", "cents": "cent", "milles": "mille"}


_ONE_DIGIT = r"(?:z[ée]ro|un|deux|trois|quatre|cinq|six|sept|huit|neuf)"
#: au moins quatre chiffres dictés à la suite, où qu'ils soient dans la phrase
_DICTATED = re.compile(rf"(?i)\b{_ONE_DIGIT}(?:[ ,.-]+{_ONE_DIGIT}){{3,}}\b")


def _spelled(text: str) -> str:
    """« De, Zéro, De, Cinq, Zéro. » → 20250 : phrase faite uniquement de chiffres dictés (« deux » entendu « de »)."""
    words = fold(text).split()
    digits = [str(_DIGIT_WORDS[w]) if w in _DIGIT_WORDS else w if re.fullmatch(r"\d", w) else "2" if w in ("de", "deu") else None
              for w in words]
    sure = sum(w not in ("de", "deu") for w in words)
    return "".join(digits) + "." if len(words) in (4, 5) and None not in digits and sure >= 2 else text


def clean_transcript(text: str) -> str:
    """Recolle les numéros découpés à l'oral : « 2-0-2-5-0 », « 2.0.2.5.0 », « 20.250 », « 1 042 », « c20250 »."""
    text = re.sub(r"\b[cC][’'-]?(?=\d)", "c'est ", _spelled(text or ""))          # « code postal c'est 20250 » écrit « C20250 »
    text = _DICTATED.sub(lambda m: "".join(str(_DIGIT_WORDS[fold(w)]) for w in re.findall(r"\w+", m[0])), text)
    text = re.sub(r"(?i)(?<=\d)([ ,.-]+)h[ée]ros?\b", r"\g<1>0", text)     # « deux, zéro » écrit « 2 héros »
    text = re.sub(r"\b\d(?:[.,\-– ]+\d){2,}\b", lambda m: re.sub(r"\D", "", m[0]), text)
    text = re.sub(r"(?<=\d)[-–](?=\d)", "", text)
    text = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", text)
    return normalize_spoken_numbers(text).strip()


# ---------------------------------------------------------------------- nombres
@dataclass(frozen=True)
class Number:
    digits: str | None          # None : nombre entendu mais impossible à lire avec certitude
    before: tuple[str, ...]     # mots qui précèdent, dans la même proposition


def clauses(text: str) -> list[str]:
    return [c for c in re.split(r"[;:!?\n]|,(?!\d)|\.(?!\d)", text) if c.strip()]


def _read_words(run: list[str]) -> str | None:
    """« mille quarante-deux » → 1042 ; « deux zéro deux cinq zéro » → 20250 ; None si la lecture est ambiguë."""
    words = [_CANON.get(w, w) for w in run if w != "et"]
    if len(words) >= 3 and all(w in _DIGIT_WORDS for w in words):
        return "".join(str(_DIGIT_WORDS[w]) for w in words)
    value = words_to_int(" ".join(words))
    if value is None or value > 999_999:
        return None
    spoken = [_CANON.get(w, w) for w in fold(int_to_words(value)).split() if w != "et"]
    return str(value) if spoken == words else None


def numbers(text: str) -> list[Number]:
    out: list[Number] = []
    for clause in clauses(text):
        tokens, i = fold(clause).split(), 0
        while i < len(tokens):
            before, token = tuple(tokens[max(0, i - 3):i]), tokens[i]
            if token.isdigit():
                # « 1042 20250 » dictés d'un trait puis recollés : 4 + 5 chiffres
                out += ([Number(token[:4], before), Number(token[4:], ())] if len(token) == 9
                        else [Number(token, before)])
                i += 1
            elif token in NUMBER_WORDS:
                j = i + 1
                while j < len(tokens) and (tokens[j] in NUMBER_WORDS
                                           or (tokens[j] == "et" and j + 1 < len(tokens) and tokens[j + 1] in NUMBER_WORDS)):
                    j += 1
                if tokens[i:j] != ["un"]:                       # « un » seul : article
                    out.append(Number(_read_words(tokens[i:j]), before))
                i = j
            else:
                i += 1
    return out


@dataclass(frozen=True)
class Identity:
    order: tuple[str, ...] = ()      # numéros de commande entendus (plusieurs = ambigu)
    postal: tuple[str, ...] = ()
    name: str | None = None
    unreadable: bool = False         # un nombre a été dit mais n'est pas lisible avec certitude


_STREET = r"(?:rue|avenue|av|boulevard|bd|place|chemin|impasse|allée|allee|route|quai|cours|square|lotissement|résidence)"
_NOT_A_NAME = frozenset(
    "je suis c est ce m appelle mon ma mes nom prenom au a de la le les l du d numero commande code postal et oui non "
    "bonjour bonsoir merci alors euh voila ecoutez s il vous plait te tres bien voudrais veux souhaite aimerais annuler "
    "annulez annule annulation modifier changer confirmer confirme pour en mademoiselle madame monsieur ok d accord "
    "suivi suivre ou savoir connaitre statut avoir avec cette votre ici donc numeros client cliente habite paris "
    "mes les des une vos nos ses cette quelques c'est sont est-ce que qui quoi quel quelle comment quand pas ne n j ai moi identite identifiant voici tiens "
    "moncode postale postales faux fausse incorrect incorrecte inexact inexacte erreur correct exact bon bonne mauvais mauvaise juste vrai "
    "information informations corriger corrigez trompe trompee note notez repete repeter lettre lettres epeler epelle famille si moi "
    "merci silence allo attends attendez mille cent vingt trente quarante cinquante soixante zero".split()) | NUMBER_WORDS


_DETERMINERS = frozenset("mes les des une un vos nos ses cette quelques".split())
_SENTENCE = re.compile(r"\b(?:ne|pas|rien|on|vous|je (?!suis|m appelle))")


def find_runs(parts: list[str]) -> list[list[str]]:
    """Groupes de mots qui peuvent former un nom (ni mot courant, ni nombre)."""
    runs: list[list[str]] = [[]]
    for clause in parts:
        common = False                                       # « mes attendus », « une question » : pas un nom
        for word in re.findall(r"\d+|[^\W\d_]+(?:['’-][^\W\d_]+)*", clause):
            if word.isdigit() or all(p in _NOT_A_NAME for p in fold(word).split()):
                runs.append([])
                common = fold(word) in _DETERMINERS
            elif not common:
                runs[-1].append(word)
        runs.append([])
    return [r for r in runs if r]


#: noms des lettres tels que les écrivent les modèles de transcription (« bé é enne a elle i »)
_LETTER_NAMES = {"be": "b", "bee": "b", "ce": "c", "de": "d", "effe": "f", "ef": "f", "ge": "g", "hache": "h", "ache": "h",
                 "ji": "j", "gi": "j", "ka": "k", "elle": "l", "el": "l", "aime": "m", "emme": "m", "em": "m", "enne": "n",
                 "haine": "n", "en": "n", "oh": "o", "eau": "o", "pe": "p", "ku": "q", "cu": "q", "erre": "r", "air": "r",
                 "er": "r", "esse": "s", "es": "s", "te": "t", "the": "t", "hu": "u", "ve": "v", "ixe": "x", "ix": "x",
                 "zede": "z", "zed": "z"}


def spelled_name(text: str) -> str | None:
    """« B, E, N, A, L, I » ou « bé é enne a elle i » → « Benali ». Au moins trois lettres, dont une isolée."""
    words = fold(re.sub(r"(?i)\bi grec\b", "y", re.sub(r"(?i)\bdouble v[eé]\b", "w", text))).split()
    run: list[str] = []
    for w in [*words, ""]:
        letter = w if len(w) == 1 and w.isalpha() else _LETTER_NAMES.get(w)
        if letter:
            run.append(letter if len(w) > 1 else w.upper())
        elif len(run) >= 3 and any(c.isupper() for c in run):
            return "".join(run).capitalize()
        else:
            run = []
    return None


def find_name(text: str, proposed: str | None, expected: bool) -> str | None:
    """Nom dit par le client. La proposition du NLU n'est gardée que si ses mots sont dans la phrase."""
    if expected and (letters := spelled_name(text)):
        return letters
    words = re.findall(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", text)
    runs = find_runs(clauses(text))
    if proposed:
        spoken = {p for w in words for p in fold(w).split()}
        kept = [w for w in proposed.split() if set(fold(w).split()) <= spoken and fold(w) not in _NOT_A_NAME]
        for run in runs:                                     # nom tronqué par le modèle : on reprend le groupe entier
            if kept and {fold(w) for w in kept} <= {fold(w) for w in run} and len(run) <= 4:
                return " ".join(run)
        if kept and any(fold(w) in {fold(r) for run in runs for r in run} for w in kept):
            return " ".join(kept)
    introduced = re.search(r"(?:au nom de|m['’ ]appelle|nom (?:est|c['’ ]est))\s+", text, re.I)
    if introduced:
        tail = find_name(text[introduced.end():], None, True)
        if tail:
            return tail
    pair = re.fullmatch(r"\W*([^\W\d_]+), ([^\W\d_]+)\W*(?:\d[\d\W]*)?", text)
    if expected and pair and not any(fold(w) in _NOT_A_NAME for w in pair.groups()):
        return " ".join(pair.groups())                       # « Omar, Ziani, 202. » : virgules de la transcription
    if expected and not is_question(text):
        # « je ne sais pas » ou « je veux… » n'est pas un nom : seules les propositions sans phrase comptent
        clean = find_runs([c for c in clauses(text) if not _SENTENCE.search(fold(c) + " ")])
        clean = list({fold(" ".join(r)): r for r in clean}.values())     # « Sara Benali, Sara Benali » : nom répété
        if len(clean) == 1 and len(clean[0]) <= 4:
            return " ".join(clean[0])
        if len(clean) == 2 and len(clean[0]) == len(clean[1]) == 1 and f"{clean[0][0]}, {clean[1][0]}" in text:
            return f"{clean[0][0]} {clean[1][0]}"             # « Non, non, c'est Sara, Benali. »
    return None


def identity(text: str, proposed_name: str | None, expected: list[str]) -> Identity:
    found, orders, postals, unreadable = numbers(text), [], [], False
    if address(text):                                        # le code postal d'une adresse n'est pas une identité
        return Identity()
    for n in found:
        near = set(n.before)
        if n.digits is None:
            unreadable = True
        elif "postal" in near or (expected == ["code_postal"] and "commande" not in near):
            postals.append(n.digits)
        elif near & {"commande", "numero"} or (expected == ["numero_commande"]) or len(n.digits) == 4:
            if len(n.digits) < 4:                            # « la commande mi 40 » : numéro tronqué, jamais deviné
                unreadable = True
            else:
                orders.append(n.digits)
        elif len(n.digits) == 5:
            postals.append(n.digits)
        elif len(n.digits) >= 3:
            unreadable = True                                # ni un numéro de commande, ni un code postal
    uniq = lambda xs: tuple(dict.fromkeys(xs))  # noqa: E731
    name = find_name(text, proposed_name, "nom" in expected or bool(orders or postals))
    return Identity(uniq(orders), uniq(postals), name, unreadable)


# ---------------------------------------------------------------------- modification
def address(text: str) -> str | None:
    """Adresse dictée, à partir du numéro de rue ; la politique vérifie ensuite qu'elle est complète."""
    m = re.search(rf"(\d+(?: ?(?:bis|ter))?|[a-zéè-]+(?:[ -][a-zéè-]+)??),? +({_STREET})\b.*", text, re.I)
    if not m:
        return None
    start = m.group(1)
    if not start[0].isdigit():                               # « douze rue des Lilas »
        words = re.split(r"[ -]", fold(start))
        read = [_read_words(words[k:]) for k in range(len(words)) if all(w in NUMBER_WORDS for w in words[k:])]
        if not read or not read[0]:
            return None
        start = read[0]
    value = f"{start} {text[m.start(2):]}"
    value = re.sub(r"[ ,]*(s['’ ]il (?:vous|te) pla[iî]t|merci|voil[aà])\W*$", "", value, flags=re.I)
    return re.sub(r"\s+", " ", value).strip(" ,.;:!?")


SLOT_WORDS = {"matin": "matin", "matinee": "matin", "apres midi": "apres midi", "aprem": "apres midi",
              "soir": "soir", "soiree": "soir"}


def delivery_slots(text: str) -> list[str]:
    """Créneaux demandés (« plutôt que le soir » et « au lieu du matin » écartent la valeur citée)."""
    f = re.sub(r"\b(?:plutot que|au lieu (?:de|du|d))\s+(?:l |le |la |en )?(?:apres midi|\w+)", " ", fold(text))
    found = [v for w, v in SLOT_WORDS.items() if re.search(rf"\b{w}\b", f)]
    if not found:
        for h in re.findall(r"\b(\d{1,2}) ?h(?:eures?)?\b", f):
            hour = int(h)
            found += ["matin"] if 8 <= hour < 12 else ["apres midi"] if 12 <= hour < 18 else ["soir"] if 18 <= hour <= 21 else []
    return list(dict.fromkeys(found))


_UNITS = {"exemplaire", "exemplaires", "unite", "unites", "article", "articles", "piece", "pieces", "fois", "de", "au", "a",
          "seul", "seule", "s", "pour", "en", "merci", "sur"}


def quantity(text: str, products: list[str]) -> tuple[int | None, str | None]:
    """(quantité, article cité). L'article n'est rattaché à la commande que s'il y correspond."""
    f = re.sub(r"\bau lieu (?:de|d|du)\b.*", " ", fold(text))
    value, noun = None, None
    for m in re.finditer(r"\b(\d{1,2}|un|une|deux|trois|quatre|cinq|six|sept|huit|neuf|dix)\b(?: (\w+))?", f):
        word = m.group(1)
        if word in ("un", "une") and not re.search(rf"\b(quantite|exemplaire|seule?|garde\w*|mettez|plus que)\b", f):
            continue
        value = int(word) if word.isdigit() else {**_DIGIT_WORDS, "une": 1, "dix": 10}[word]
        if m.group(2) in NUMBER_WORDS and m.group(2) not in ("un", "une"):      # « deux cent trois » : pas une quantité
            value = None
            break
        noun = m.group(2) if m.group(2) and m.group(2) not in _UNITS else None
        break
    return value, find_product(text, products) or noun


def _stem(word: str) -> str:
    return word.rstrip("sx")


def find_product(text: str, products: list[str]) -> str | None:
    said = {_stem(w) for w in fold(text).split()}
    hits = [p for p in products if {_stem(w) for w in fold(p).split() if len(w) > 3} & said]
    return hits[0] if len(hits) == 1 else None


# ---------------------------------------------------------------------- oui / non
_YES = frozenset("oui ouais ouai ok okay accord confirme confirmes confirmer exact exacte exactement correct absolument parfait parfaitement "
                 "volontiers effectivement certainement".split())
_YES_PHRASES = ("d accord", "c est ca", "c est bien ca", "c est bon", "allez y", "vas y", "tout a fait", "bien sur",
                "je veux bien", "avec plaisir")
_FILLER = frozenset("je j l la le les ca cela euh ah oh alors bon ben bah et donc merci beaucoup madame monsieur s il vous te "
                    "plait c est bien a y allez vas bonjour mademoiselle tres en effet bonne".split())
_NO = re.compile(r"\b(non|nan|pas|ne|n|jamais|rien|stop|arretez|arrete|laissez tomber|laisse tomber|surtout)\b")
_HESITATION = re.compile(r"\b(mais|sauf|attend\w*|peut etre|je (?:ne )?sais pas|hesite|finalement|plutot|en fait|sinon|minute|instant|"
                         r"reflechi\w*|pense|crois|si)\b")


def is_yes(text: str, allowed: frozenset[str] = frozenset()) -> bool:
    """« Oui » explicite et sans rien d'autre : toute réserve, question ou nouvelle demande l'invalide."""
    f = fold(text)
    if "?" in text or _NO.search(f) or _HESITATION.search(f):
        return False
    said_yes = False
    for phrase in _YES_PHRASES:
        if re.search(rf"\b{phrase}\b", f):
            said_yes, f = True, re.sub(rf"\b{phrase}\b", " ", f)
    words = f.split()
    said_yes = said_yes or any(w in _YES for w in words)
    return said_yes and all(w in _YES or w in _FILLER or w in allowed for w in words)


def mentions_yes(text: str) -> bool:
    f = fold(text)
    return any(w in _YES for w in f.split()) or any(re.search(rf"\b{p}\b", f) for p in _YES_PHRASES)


def is_no(text: str) -> bool:
    """Refus simple, sans autre demande."""
    f = fold(text)
    if mentions_yes(text) or not re.search(r"\b(non|nan|laissez tomber|laisse tomber|surtout pas|pas du tout|stop|arretez)\b", f):
        return False
    rest = re.sub(r"\b(non|nan|laissez tomber|laisse tomber|surtout pas|pas du tout|stop|arretez|finalement|merci|ca ira|"
                  r"c est bon|rien|tout|d autre|pas|je ne veux plus|ne|n|rien d autre|autre|chose)\b", " ", f)
    return all(w in _FILLER for w in rest.split())


WANTS = re.compile(r"\b(je (?:veux|voudrais|souhaite\w*|aimerais|desire|prefere\w*)|j aimerais|pouvez vous|peux tu|merci de|"
                   r"il faut|faudrait|annule[zr]?|modifie[zr]?|change[zr]?|mettez|(?<!vous )livrez|passez(?! moi)|confirmez)\b")
QUESTION = re.compile(r"^(?:et |mais |alors |euh |bonjour |d accord |ok |dites moi )*(?:quel\w*|comment|combien|quand|ou est|ou en|"
                      r"pourquoi|est ce|qu est ce|que |qu |peut on|puis je|avez vous|acceptez|faites vous|proposez|y a t il|"
                      r"c est quoi|jusqu)")


def is_question(text: str) -> bool:
    return "?" in text or bool(QUESTION.search(fold(text)))
