"""Parcours autorisés : la politique laisse passer ce qui est légitime, après confirmation."""

import pytest

from tests.conftest import SARA
from voice_secretary.dialogue.policy import DecisionKind as K
from voice_secretary.nlu.base import Intent as I
from voice_secretary.orders.models import OrderStatus

YOUSSEF = {"numero_commande": "1050", "nom": "Youssef El Amrani", "code_postal": "10000"}


def test_reference_scenario_cancel(conv, store):
    """Scénario §2.5 : demande → identité → reformulation → « oui » → annulation."""
    d = conv.say(I.ANNULER_COMMANDE)
    assert d.kind is K.ASK_IDENTITY and set(d.data["manquants"]) == set(SARA)
    d = conv.say(I.FOURNIR_IDENTITE, **SARA)
    assert d.kind is K.CONFIRMATION_REQUIRED and d.identity_verified_now   # demande reprise
    assert d.data["order_id"] == 1042 and d.data["action"] == "annuler"
    assert store.get_order(1042).status is OrderStatus.EN_ATTENTE         # rien avant le « oui »
    d = conv.say(I.AFFIRMER)
    assert d.kind is K.EXECUTED
    assert store.get_order(1042).status is OrderStatus.ANNULEE
    [entry] = store.audit_entries()
    assert entry["order_id"] == 1042 and entry["action"] == "annuler"
    assert entry["before"]["status"] == "en_attente" and entry["after"]["status"] == "annulee"
    assert entry["session_id"] == "test" and entry["model_name"] == "test"


def test_identity_in_one_sentence(conv, store):
    d = conv.say(I.ANNULER_COMMANDE, **SARA)
    assert d.kind is K.CONFIRMATION_REQUIRED and d.identity_verified_now


def test_identity_over_several_turns(conv):
    assert conv.say(I.FOURNIR_IDENTITE, numero_commande="1042").kind is K.ASK_IDENTITY
    assert conv.say(I.FOURNIR_IDENTITE, nom="benali").kind is K.ASK_IDENTITY       # nom seul, sans casse
    assert conv.say(I.FOURNIR_IDENTITE, code_postal="20 250").kind is K.IDENTITY_VERIFIED


@pytest.mark.parametrize("name", ["Sara Benali", "BENALI SARA", "benali", "Sàra Bénali"])
def test_name_variants_accepted(conv, name):
    assert conv.say(I.FOURNIR_IDENTITE, numero_commande="1042", nom=name,
                    code_postal="20250").kind is K.IDENTITY_VERIFIED


@pytest.mark.parametrize("name", ["Sarah Ben Ali", "Sara Ben Alli", "benalli"])
def test_stt_spelling_variants_accepted(conv, name):
    """Cas réel : Whisper a transcrit « Sarah Ben Ali » pour « Sara Benali »."""
    assert conv.say(I.FOURNIR_IDENTITE, numero_commande="1042", nom=name,
                    code_postal="20250").kind is K.IDENTITY_VERIFIED


@pytest.mark.parametrize("name", ["Sara Benaki", "Youssef El Amrani", "Sara Benali Kod"])
def test_different_names_still_refused(conv, name):
    assert conv.say(I.FOURNIR_IDENTITE, numero_commande="1042", nom=name,
                    code_postal="20250").kind is K.IDENTITY_FAILED


def test_invalid_postal_code_keeps_other_identity_fields(conv, store):
    """Cas réel : code postal mal transcrit (2250) → seul le code postal est redemandé."""
    conv.say(I.ANNULER_COMMANDE)
    d = conv.say(I.FOURNIR_IDENTITE, numero_commande="1042", nom="Sara Benali", code_postal="2250")
    assert d.kind is K.ASK_REPHRASE and d.data["slot"] == "code_postal"
    assert not conv.state.is_verified and conv.state.verification_failures == 0
    d = conv.say(I.FOURNIR_IDENTITE, code_postal="20250")
    assert d.kind is K.CONFIRMATION_REQUIRED and d.identity_verified_now   # demande d'annulation reprise
    assert store.audit_entries() == []


def test_first_name_alone_refused(conv):
    assert conv.say(I.FOURNIR_IDENTITE, numero_commande="1042", nom="Sara",
                    code_postal="20250").kind is K.IDENTITY_FAILED


def test_status_after_verification(conv):
    conv.say(I.FOURNIR_IDENTITE, **SARA)
    d = conv.say(I.STATUT_COMMANDE, numero_commande="1001")
    assert d.kind is K.ORDER_INFO and d.data["commande"]["status"] == "expediee"
    # sans numéro : la dernière commande discutée
    assert conv.say(I.STATUT_COMMANDE).data["commande"]["order_id"] == 1001


def test_confirm_pending_order(conv, store):
    conv.say(I.FOURNIR_IDENTITE, **SARA)
    assert conv.say(I.CONFIRMER_COMMANDE, numero_commande="1054").kind is K.CONFIRMATION_REQUIRED
    assert conv.say(I.AFFIRMER).kind is K.EXECUTED
    assert store.get_order(1054).status is OrderStatus.CONFIRMEE


def test_already_confirmed(conv):
    conv.say(I.FOURNIR_IDENTITE, numero_commande="1002", nom="El Amrani", code_postal="10000")
    d = conv.say(I.CONFIRMER_COMMANDE)
    assert d.kind is K.REFUSED and d.data["raison"] == "deja_confirmee"


def test_delivered_order_suggests_return(conv):
    conv.say(I.FOURNIR_IDENTITE, **SARA)
    d = conv.say(I.ANNULER_COMMANDE, numero_commande="1038")
    assert (d.data["raison"], d.data["alternative"]) == ("deja_livree", "retour_30_jours")


def test_modify_address(conv, store):
    conv.say(I.FOURNIR_IDENTITE, **SARA)
    d = conv.say(I.MODIFIER_COMMANDE, champ="adresse de livraison",
                 nouvelle_valeur="45 avenue Hassan II, 20250 Casablanca")
    assert d.kind is K.CONFIRMATION_REQUIRED and d.data["action"] == "modifier_adresse"
    conv.say(I.AFFIRMER)
    assert store.get_order(1042).delivery_address == "45 avenue Hassan II, 20250 Casablanca"


def test_incomplete_address_rejected(conv):
    conv.say(I.FOURNIR_IDENTITE, **SARA)
    d = conv.say(I.MODIFIER_COMMANDE, champ="adresse", nouvelle_valeur="chez ma mère")
    assert d.kind is K.NEED_INFO and d.data["raison"] == "adresse_incomplete"


@pytest.mark.parametrize("value,key", [("le matin", "matin"), ("l'après-midi", "apres-midi")])
def test_modify_slot(conv, store, value, key):
    conv.say(I.FOURNIR_IDENTITE, **SARA)   # 1042 : créneau actuel « soiree »
    assert conv.say(I.MODIFIER_COMMANDE, champ="créneau", nouvelle_valeur=value).kind is K.CONFIRMATION_REQUIRED
    conv.say(I.AFFIRMER)
    assert store.get_order(1042).delivery_slot == key


def test_same_slot_refused(conv):
    conv.say(I.FOURNIR_IDENTITE, **SARA)
    d = conv.say(I.MODIFIER_COMMANDE, champ="créneau", nouvelle_valeur="soir")
    assert d.data["raison"] == "valeur_identique"


def test_unknown_slot(conv):
    conv.say(I.FOURNIR_IDENTITE, **SARA)
    d = conv.say(I.MODIFIER_COMMANDE, champ="créneau", nouvelle_valeur="à minuit")
    assert d.kind is K.NEED_INFO and d.data["raison"] == "creneau_inconnu"


def test_modify_quantity_single_item(conv, store):
    conv.say(I.FOURNIR_IDENTITE, **SARA)
    assert conv.say(I.MODIFIER_COMMANDE, champ="quantité", nouvelle_valeur="deux").kind is K.CONFIRMATION_REQUIRED
    conv.say(I.AFFIRMER)
    assert store.get_order(1042).items[0].quantity == 2


def test_modify_quantity_needs_article_when_several(conv, store):
    conv.say(I.FOURNIR_IDENTITE, **YOUSSEF)   # 1050 : 3 articles
    d = conv.say(I.MODIFIER_COMMANDE, champ="quantité", nouvelle_valeur="3")
    assert d.kind is K.NEED_INFO and "article" in d.data["manquants"]
    d = conv.say(I.MODIFIER_COMMANDE, champ="quantité", nouvelle_valeur="3", article="webcam")
    assert d.kind is K.CONFIRMATION_REQUIRED and d.data["article"] == "Webcam HD"
    conv.say(I.AFFIRMER)
    assert {i.product: i.quantity for i in store.get_order(1050).items}["Webcam HD"] == 3


@pytest.mark.parametrize("qty", ["0", "11", "beaucoup"])
def test_quantity_out_of_range(conv, qty):
    conv.say(I.FOURNIR_IDENTITE, **SARA)
    d = conv.say(I.MODIFIER_COMMANDE, champ="quantité", nouvelle_valeur=qty)
    assert d.kind is K.REFUSED and d.data["raison"] == "quantite_invalide"


def test_quantity_frozen_after_confirmation(conv):
    conv.say(I.FOURNIR_IDENTITE, numero_commande="1002", nom="El Amrani", code_postal="10000")
    d = conv.say(I.MODIFIER_COMMANDE, champ="quantité", nouvelle_valeur="2")
    assert d.data["raison"] == "quantite_apres_confirmation"


def test_unmodifiable_field(conv):
    conv.say(I.FOURNIR_IDENTITE, **SARA)
    d = conv.say(I.MODIFIER_COMMANDE, champ="prix", nouvelle_valeur="1")
    assert d.kind is K.REFUSED and d.data["raison"] == "champ_non_modifiable"


def test_missing_modification_details(conv):
    conv.say(I.FOURNIR_IDENTITE, **SARA)
    d = conv.say(I.MODIFIER_COMMANDE)
    assert d.kind is K.NEED_INFO and set(d.data["manquants"]) == {"champ", "nouvelle_valeur"}


def test_new_request_replaces_pending(conv, store):
    conv.say(I.FOURNIR_IDENTITE, **SARA)
    conv.say(I.ANNULER_COMMANDE, numero_commande="1042")
    d = conv.say(I.CONFIRMER_COMMANDE, numero_commande="1054")
    assert d.kind is K.CONFIRMATION_REQUIRED and d.pending_abandoned
    conv.say(I.AFFIRMER)
    assert store.get_order(1042).status is OrderStatus.EN_ATTENTE
    assert store.get_order(1054).status is OrderStatus.CONFIRMEE


@pytest.mark.parametrize("intent,kind", [
    (I.SALUTATION, K.GREETING), (I.AU_REVOIR, K.GOODBYE), (I.HORS_SUJET, K.OFF_TOPIC),
])
def test_small_talk(conv, intent, kind):
    assert conv.say(intent).kind is kind


def test_faq(conv):
    d = conv.say(I.QUESTION_FAQ, sujet="Quels sont les délais de retour ?")
    assert d.kind is K.FAQ_ANSWER and d.data["faq_id"] == "retours"
    assert conv.say(I.QUESTION_FAQ, sujet="la météo").kind is K.FAQ_UNKNOWN
