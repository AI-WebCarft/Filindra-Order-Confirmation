"""Forme parlée commune à tous les STT. Exemples tirés de train/validation ou inventés, jamais du test."""

import csv
from pathlib import Path

import pytest

from voice_secretary.evaluation.stt_metrics import normalize_for_wer as N, number_accuracy, numbers_in, score
from voice_secretary.stt.scratch_model import ALPHABET, targets_to_text, text_to_targets

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("a,b", [
    ("1\u00a0400 personnes", "mille quatre cents personnes"), ("1\u202f400", "mille quatre cents"),
    ("6 500", "six mille cinq cents"), ("de 11\u00a0000 à 22\u00a0500 $ l'once",
                                        "de onze mille à vingt-deux mille cinq cents dollars l'once"),
    ("4 000 000", "quatre millions"), ("1000000", "un million"), ("2 000 000 000", "deux milliards"),
    ("3 850 km²", "trois mille huit cent cinquante kilomètres carrés"), ("500 m²", "cinq cents mètres carrés"),
    ("le 1er juillet", "le premier juillet"), ("la 1re fois", "la première fois"), ("1ère", "première"),
    ("la 7e île", "la septième île"), ("au 18ème", "au dix-huitième"), ("le 5e", "le cinquième"),
    ("le 9e", "le neuvième"), ("21e", "vingt et unième"), ("80e", "quatre vingtième"), ("200e", "deux centième"),
    ("XIXᵉ", "xixe"), ("2nd", "second"), ("2nde", "seconde"), ("4e", "quatrième"),
    ("8 % depuis", "huit pour cent depuis"), ("8% depuis", "huit pour cent depuis"), ("5 €", "cinq euros"),
    ("€5", "cinq euros"), ("$ 2,50 ", "deux virgule cinquante dollars"), ("25 °C", "vingt cinq degrés celsius"),
    ("10h30", "dix heures trente"), ("10 h 30", "dix heures trente"), ("10:30", "dix heures trente"),
    ("1h", "une heure"), ("à 8 h", "à huit heures"), ("8h05", "huit heures cinq"), ("8h00", "huit heures"),
    ("90 km/h", "quatre vingt dix kilomètres heure"), ("illustration 1.1", "illustration un virgule un"),
    ("3,05", "trois virgule zéro cinq"), ("code 02100", "code zéro deux mille cent"), ("007", "zéro zéro sept"),
    ("1000 42", "mille quarante deux"), ("20 250", "vingt mille deux cent cinquante"),
    ("7 5 0 0 1", "sept cinq zéro zéro un"), ("en 2004 2005", "en deux mille quatre deux mille cinq"),
    ("b52", "b cinquante deux"), ("n°12", "numéro douze"), ("01 23 45 67 89",
     "zéro un vingt trois quarante cinq soixante sept quatre vingt neuf"),
    ("são jardín słania", "sao jardin slania"), ("a_b", "a b"), ("l\u2019été", "l'été"), ("0", "zéro"),
    ("1234567890123", "un deux trois quatre cinq six sept huit neuf zéro un deux trois"),
    ("12 345 6", "douze trois cent quarante cinq six"), ("3 km ²", "trois kilomètres carrés"),
    ("500m²", "cinq cents mètres carrés"),
    ("2000 000", "deux mille zéro zéro zéro"),
])
def test_same_spoken_form(a, b):
    assert N(a) == N(b)


@pytest.mark.parametrize("a,b", [("1042", "1043"), ("02100", "2100"), ("1er", "1"), ("été", "ete"), ("8 %", "8"),
                                 ("1 400", "400"), ("5 €", "5 $"), ("10h30", "10")])
def test_different_stays_different(a, b):
    assert N(a) != N(b)


@pytest.mark.parametrize("text,nums", [
    ("commande 1042", ["1042"]), ("code 02100", ["02100"]), ("un chat et une porte", []), ("21 chats", ["21"]),
    ("71", ["71"]), ("vingt et un", ["21"]), ("8 %", ["8"]), ("000", ["000"]), ("1 400 et 3", ["1400", "3"]),
    ("deux millions", ["deux million"]), ("7 5 0 0 1", ["sept cinq zéro zéro un"]), ("101", ["101"]), ("mille", ["1000"]),
])
def test_numbers(text, nums):
    assert numbers_in(text) == nums


def test_number_accuracy_is_one_to_one():
    assert number_accuracy(["12 et 12"], ["12"]) == 0.5
    assert number_accuracy(["commande 13"], ["commande treize"]) == 1
    with pytest.raises(ValueError):
        number_accuracy(["1"], [])
    with pytest.raises(ValueError):
        score(["a"], [])


def test_real_transcriptions_have_no_floor():
    """Sur train et validation : une transcription parfaite donne WER 0 et 100 % des nombres ; aucun caractère perdu."""
    with (ROOT / "data/manifests/fleurs/fleurs_fr_fr.csv").open(encoding="utf-8") as f:
        texts = [r["transcription"] for r in csv.DictReader(f) if r["split"] != "test"]
    out = [targets_to_text(text_to_targets(t)) for t in texts]
    for t, o in zip(texts, out, strict=True):
        assert N(o) == N(t) == N(N(t)) and o
        assert not set(N(t)) - set(ALPHABET), t
    assert number_accuracy(texts, out) == 1.0
