import pytest

from voice_secretary.nlu.base import Intent, SlotType
from voice_secretary.nlu.schema import NLUFormatError, extract_json_object, parse_model_output


def test_extracts_json_from_noisy_output():
    raw = 'Voici : ```json\n{"intention": "annuler_commande", "slots": {"numero_commande": "1042"}}\n```'
    assert extract_json_object(raw)["intention"] == "annuler_commande"


def test_braces_inside_strings():
    assert extract_json_object('{"a": "x } y", "b": 1}') == {"a": "x } y", "b": 1}


@pytest.mark.parametrize("raw", ["", "pas de json", "{cassé", "[1, 2]"])
def test_no_json(raw):
    with pytest.raises(NLUFormatError):
        extract_json_object(raw)


def test_parse_valid():
    r = parse_model_output('{"intention": "annuler_commande", "slots": {"numero_commande": 1042}}',
                           "annuler la commande 1042", "m")
    assert r.intent is Intent.ANNULER_COMMANDE
    assert r.slots == {SlotType.NUMERO_COMMANDE: "1042"}
    assert r.model_name == "m" and r.raw_output


def test_unknown_intent_rejected():
    with pytest.raises(NLUFormatError, match="Intention hors liste"):
        parse_model_output('{"intention": "supprimer_base", "slots": {}}', "x", "m")


def test_unknown_slot_dropped():
    """Cas réel : Qwen a produit un slot « champs » pour une question FAQ."""
    r = parse_model_output('{"intention": "question_faq", "slots": {"champs": "x", "sujet": "remboursement"}}',
                           "délais de remboursement ?", "m")
    assert r.intent is Intent.QUESTION_FAQ and r.slots == {SlotType.SUJET: "remboursement"}


def test_number_copied_from_context_dropped():
    """Cas réel : « oui je confirme » → le modèle recopie des nombres de la phrase précédente."""
    r = parse_model_output('{"intention": "annuler_commande", "slots": {"numero_commande": "1042", "code_postal": "79"}}',
                           "oui je confirme", "m")
    assert r.slots == {}


def test_empty_values_dropped():
    r = parse_model_output('{"intention": "statut_commande", "slots": {"numero_commande": null, "nom": ""}}',
                           "où en est ma commande", "m")
    assert r.slots == {}


def test_hallucinated_number_dropped():
    """Le client a dit 1042, le modèle propose 1050 : la valeur inventée est retirée."""
    r = parse_model_output('{"intention": "annuler_commande", "slots": {"numero_commande": "1050"}}',
                           "annulez la commande 1042", "m")
    assert SlotType.NUMERO_COMMANDE not in r.slots


def test_spaced_digits_accepted():
    r = parse_model_output('{"intention": "fournir_identite", "slots": {"code_postal": "20250"}}',
                           "mon code postal est 20 250", "m")
    assert r.slots[SlotType.CODE_POSTAL] == "20250"


def test_non_numeric_number_dropped_but_intent_kept():
    """Cas réel observé avec Qwen : valeur inventée non numérique alors que le client n'a pas donné de numéro."""
    r = parse_model_output('{"intention": "annuler_commande", "slots": {"numero_commande": "commande_anonimaire"}}',
                           "Bonjour, je voudrais annuler ma commande", "m")
    assert r.intent is Intent.ANNULER_COMMANDE and r.slots == {}


def test_number_in_words_trusted():
    r = parse_model_output('{"intention": "fournir_identite", "slots": {"numero_commande": "1042"}}',
                           "commande mille quarante-deux", "m")
    assert r.slots[SlotType.NUMERO_COMMANDE] == "1042"


def test_hallucinated_name_dropped():
    r = parse_model_output('{"intention": "fournir_identite", "slots": {"nom": "Youssef El Amrani"}}',
                           "je m'appelle Sara Benali", "m")
    assert SlotType.NOM not in r.slots
    r = parse_model_output('{"intention": "fournir_identite", "slots": {"nom": "Sara Benali"}}',
                           "je m'appelle sara bénali", "m")
    assert r.slots[SlotType.NOM] == "Sara Benali"
