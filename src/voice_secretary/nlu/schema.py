"""Schéma strict de la sortie d'un modèle de compréhension (§2.3, contrôle 1).

Un LLM génératif renvoie du texte. Ce module en extrait un objet JSON
`{"intention": ..., "slots": {...}}` et le transforme en `NLUResult`, ou lève
`NLUFormatError`. Il vérifie aussi que les valeurs d'identité proposées figurent bien
dans le message du client (un modèle ne doit pas « inventer » un numéro ou un nom).
"""

from __future__ import annotations

import json
import re
from typing import Any

from voice_secretary.nlu.base import Intent, NLUResult, SlotType
from voice_secretary.text.normalize import fold


class NLUFormatError(ValueError):
    """Sortie du modèle inexploitable : pas de JSON, intention ou slot hors liste."""


def extract_json_object(text: str) -> dict[str, Any]:
    """Premier objet JSON équilibré trouvé dans le texte (tolère ```json … ``` et du texte autour)."""
    start = text.find("{")
    while start != -1:
        depth, in_string, escaped = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_string:
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    in_string = False
            elif c == '"':
                in_string = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, dict):
                        return obj
                    break
        start = text.find("{", start + 1)
    raise NLUFormatError("Aucun objet JSON valide dans la sortie du modèle.")


_NUMBER_WORDS = frozenset(
    "zero un une deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize "
    "vingt vingts trente quarante cinquante soixante cent cents mille".split()
)


def _ground(slots: dict[SlotType, str], user_text: str) -> dict[SlotType, str]:
    """Retire les valeurs d'identité absentes du message du client (anti-hallucination)."""
    text_digits = re.sub(r"\D", " ", user_text)
    digit_groups = set(re.sub(r"(?<=\d) (?=\d)", "", text_digits).split())
    text_tokens = set(fold(user_text).split())
    has_number_words = bool(text_tokens & _NUMBER_WORDS)
    grounded: dict[SlotType, str] = {}
    for slot, value in slots.items():
        if slot in (SlotType.NUMERO_COMMANDE, SlotType.CODE_POSTAL):
            if not re.fullmatch(r"[\d\s#]+", value):
                # valeur non numérique inventée (ex. « commande_anonyme ») : on l'ignore
                # plutôt que de rejeter toute la proposition ; l'intention reste exploitable.
                continue
            if digit_groups:
                # le client a donné des chiffres : la valeur doit en faire partie
                if re.sub(r"\D", "", value) not in digit_groups:
                    continue
            elif not has_number_words:
                # ni chiffres ni nombre en lettres dans le message : valeur copiée d'ailleurs
                continue
        if slot is SlotType.NOM and not set(fold(value).split()) <= text_tokens:
            continue
        grounded[slot] = value
    return grounded


def parse_model_output(raw: str, user_text: str, model_name: str) -> NLUResult:
    obj = extract_json_object(raw)
    intent_value = obj.get("intention", obj.get("intent"))
    try:
        intent = Intent(str(intent_value).strip())
    except ValueError:
        raise NLUFormatError(f"Intention hors liste : {intent_value!r}") from None

    raw_slots = obj.get("slots") or {}
    if not isinstance(raw_slots, dict):
        raise NLUFormatError("`slots` doit être un objet JSON.")
    slots: dict[SlotType, str] = {}
    for key, value in raw_slots.items():
        try:
            slot = SlotType(str(key).strip())
        except ValueError:
            # slot hors liste : ignoré (jamais transmis à la politique) ; la sortie brute reste journalisée
            continue
        if value is None or isinstance(value, (dict, list, bool)):
            continue
        text = str(value).strip()
        if text and text.lower() not in {"null", "none", "inconnu", "?"}:
            slots[slot] = text

    return NLUResult(intent=intent, slots=_ground(slots, user_text), model_name=model_name, raw_output=raw)
