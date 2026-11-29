import pytest

from voice_secretary.evaluation.stt_metrics import (
    edit_distance,
    normalize_for_wer,
    number_accuracy,
    numbers_in,
    score,
)


@pytest.mark.parametrize("a,b", [
    ("Commande 1042, s'il vous plaît.", "commande mille quarante-deux s’il vous plaît"),
    ("C'est la commande 1000 42", "c'est la commande mille quarante deux"),
    ("Code postal : 20 250 !", "code postal vingt mille deux cent cinquante"),
])
def test_same_normalization_for_digits_and_words(a, b):
    assert normalize_for_wer(a) == normalize_for_wer(b)


def test_accents_kept():
    assert normalize_for_wer("Livré à Fès") == "livré à fès"


def test_edit_distance():
    assert edit_distance("a b c".split(), "a x c d".split()) == 2
    assert edit_distance([], ["a"]) == 1


def test_score():
    s = score(["je veux annuler la commande 1042"], ["je veux annuler la commande mille quarante-deux"])
    assert s.wer == 0.0 and s.cer == 0.0
    s = score(["oui je confirme"], ["oui je confirmais"])
    # « confirme » → « confirmais » : 1 mot faux sur 3 ; 3 caractères (1 substitution, 2 insertions) sur 13
    assert s.wer == pytest.approx(1 / 3) and s.cer == pytest.approx(3 / 13)


def test_numbers():
    assert numbers_in("commande mille quarante-deux, code 20 250") == ["1042", "20250"]
    acc = number_accuracy(["commande 1042 code 20250"], ["commande mille quarante deux code 2250"])
    assert acc == 0.5
    assert number_accuracy(["bonjour"], ["bonjour"]) is None
