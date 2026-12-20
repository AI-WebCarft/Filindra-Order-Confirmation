"""Corrections issues des appels réels du 20/12 : intention initiale, statut réel, écriture atomique, accueil de Filindra.

Ces tests jouent la vraie chaîne texte (NLU From Scratch réel quand il est entraîné, couche agent, politique, SQLite).
Ils ne prouvent RIEN sur le micro, la transcription ou la voix : ces parties se valident au micro (docs/TESTS_REELS.md).
"""

import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from agent.conversation import Conversation  # noqa: E402
from agent.speech import sentences, speakable  # noqa: E402
from tests.test_agent import FAQ_FR, SEED, Call, Says, scratch  # noqa: E402,F401
from voice_secretary.dialogue.policy import DecisionKind as K, SecurityPolicy  # noqa: E402
from voice_secretary.dialogue.state import DialogueState  # noqa: E402
from voice_secretary.dialogue.templates import CONTACT_QUESTION, GREETING  # noqa: E402
from voice_secretary.logging_utils import SessionLogger  # noqa: E402
from voice_secretary.nlu.base import Intent as I  # noqa: E402
from voice_secretary.orders.actions import REQUIRED_CHECKS, ActionType, Approval, ConcurrentChangeError, OrderAction  # noqa: E402
from voice_secretary.orders.rules import available_actions  # noqa: E402
from voice_secretary.orders.models import OrderStatus  # noqa: E402
from voice_secretary.orders.store import OrderStore  # noqa: E402

IDENTITY = ("Mon nom c'est Sara Benali.", "La commande 1042.", "Code postal 20250.")


def kinds(c, phrases):
    return [c.say(p).decision.kind for p in phrases]


# ---------------------------------------------------------------------- intention initiale
def test_identity_correction_never_replaces_the_cancellation(tmp_path, scratch):  # noqa: F811
    """Appel réel du 20/12, 22 h 32 : « oui change le nom … » avait remplacé l'annulation par une modification."""
    c = Call(tmp_path, scratch)
    for p in ("Je voudrais annuler ma commande.", "Mon nom c'est Sara Benani.", "La commande 1042.", "Code postal 20250."):
        c.say(p)
    assert c.say("Oui, exact.").decision.kind is K.IDENTITY_FAILED
    c.say("Oui change le nom Sara Benali.")
    assert c.state.deferred_request.intent is I.ANNULER_COMMANDE
    reply = c.say("Oui, exact.")
    assert reply.decision.kind is K.CONFIRMATION_REQUIRED and "annulation de la commande 1042" in reply.reply
    assert "modifier" not in reply.reply
    c.say("Oui.")
    assert c.writes == [("annuler", 1042)]


def test_a_stray_action_word_asks_before_replacing_the_request(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    c.say("Je voudrais annuler ma commande.")
    asked = c.say("modifier", Says(I.MODIFIER_COMMANDE))
    assert asked.decision.data["raison"] == "changement_intention" and "plutôt" in asked.reply
    assert c.state.deferred_request.intent is I.ANNULER_COMMANDE
    kept = c.say("Non.")
    assert "je garde votre demande" in kept.reply and c.state.deferred_request.intent is I.ANNULER_COMMANDE


def test_an_explicit_change_of_mind_is_followed(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    c.say("Je voudrais annuler ma commande.")
    c.say("Finalement je préfère changer le créneau de livraison.")
    assert c.state.deferred_request.intent is I.MODIFIER_COMMANDE


def test_repeated_name_after_no_no_is_kept(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    c.say("Je veux annuler ma commande.")
    c.say("Numéro de commande, c'est 1042.")
    c.say("Non, non, c'est Sara Benali, Sara Benali.")
    assert c.state.identity_slots.get("nom") == "Sara Benali" or "Sara Benali" in str(c.state.identity_slots.values())


def test_a_new_call_starts_from_nothing(tmp_path, scratch):  # noqa: F811
    first = Call(tmp_path, scratch)
    first.say("Je voudrais annuler ma commande.")
    second = Call(tmp_path, scratch)
    assert second.state.deferred_request is None and second.conv.memory.contact is None


# ---------------------------------------------------------------------- statut réel et actions possibles
def test_no_modification_details_are_asked_on_a_cancelled_order(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    c.store._conn.execute("UPDATE orders SET status = 'annulee' WHERE order_id = 1042")
    c.identify()
    reply = c.say("Je veux modifier ma commande.")
    assert reply.decision.kind is K.REFUSED and "annulée" in reply.reply and "Que voulez-vous modifier" not in reply.reply
    reply = c.say("Je voudrais changer l'adresse de livraison.")
    assert reply.decision.kind is K.REFUSED and "nouvelle adresse" not in reply.reply


def test_after_cancelling_nothing_more_is_offered_on_that_order(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    c.say("Je voudrais annuler ma commande.")
    c.say("Commande 1042, Sara Benali, code postal 20250.")
    c.say("Oui, exact.")
    done = c.say("Oui.")
    assert done.decision.kind is K.EXECUTED and "modifier" not in done.reply
    again = c.say("Je voudrais annuler ma commande.")
    assert again.decision.kind is K.REFUSED and "déjà annulée" in again.reply
    assert c.writes == [("annuler", 1042)]


def test_only_the_fields_the_status_allows_are_offered(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)                                      # commande 1045 confirmée : quantité figée
    c.say("Commande 1045, Mathis Mercier, code postal 13001.")
    c.say("Oui, exact.")
    assert c.state.is_verified
    reply = c.say("Je veux modifier ma commande.")
    assert reply.decision.kind is K.NEED_INFO and "quantité" not in reply.reply and "adresse" in reply.reply
    assert set(available_actions(OrderStatus.ANNULEE)) == set()


def test_double_confirmation_is_refused(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    for p in ("Je voudrais confirmer ma commande.", "Commande 1042, Sara Benali, code postal 20250.", "Oui, exact.", "Oui."):
        c.say(p)
    assert c.say("Je voudrais confirmer ma commande.").decision.kind is K.REFUSED
    assert c.writes == [("confirmer", 1042)]


# ---------------------------------------------------------------------- écriture atomique entre deux appels
def _approval(action, session):
    return Approval(action=action, customer_id=1, checks=REQUIRED_CHECKS, session_id=session, turn=1, model_name="test")


def test_two_simultaneous_calls_cannot_cancel_twice(tmp_path):
    db = tmp_path / "orders.sqlite"
    a, b = OrderStore.open(SEED, db), OrderStore.open(SEED, db)
    customer = a.get_order(1042).customer_id
    action = OrderAction(1042, ActionType.CANCEL)
    approval = lambda s: Approval(action=action, customer_id=customer, checks=REQUIRED_CHECKS, session_id=s,  # noqa: E731
                                  turn=1, model_name="test")
    stale = b.get_order(1042)                                        # b a vérifié avant que a écrive
    a.apply(action, approval("a"))
    b.get_order = lambda _id: stale                                  # b relit l'ancien état : le cas de la course
    with pytest.raises(ConcurrentChangeError):
        b.apply(action, approval("b"))
    rows = sqlite3.connect(db).execute("SELECT COUNT(*) FROM audit_log WHERE order_id = 1042").fetchone()[0]
    assert rows == 1


def test_a_concurrent_change_is_reported_not_hidden(tmp_path):
    db = tmp_path / "orders.sqlite"
    calls = []
    for _ in range(2):
        state, store = DialogueState(), OrderStore.open(SEED, db)
        conv = Conversation(SimpleNamespace(state=state, store=store, logger=SessionLogger(tmp_path / f"{state.session_id}.jsonl",
                            state.session_id), policy=SecurityPolicy(store, FAQ_FR)), FAQ_FR)
        conv.start("test", "templates")
        calls.append((conv, state))
    for conv, _ in calls:
        conv.turn("je veux annuler la commande 1042", Says(I.ANNULER_COMMANDE, numero_commande="1042"))
        conv.turn("commande 1042, Sara Benali, code postal 20250", Says(I.FOURNIR_IDENTITE))
        conv.turn("oui", Says(I.AFFIRMER))
    first = calls[0][0].turn("oui", Says(I.AFFIRMER))
    second = calls[1][0].turn("oui", Says(I.AFFIRMER))
    assert first.decision.kind is K.EXECUTED
    assert second.decision.kind is K.REFUSED and "déjà annulée" in second.reply


# ---------------------------------------------------------------------- accueil de Filindra
def test_greeting_is_the_exact_text_and_is_spoken_whole(tmp_path):
    c = Call(tmp_path)
    assert c.conv.memory.last_reply == GREETING and c.conv.memory.question == "contact"
    assert GREETING.startswith("Bonjour !!!\nJ’espère que vous allez bien !\nJe suis Filindra,")
    spoken = " ".join(speakable(s) for s in sentences(GREETING))
    assert "filindra" in spoken and "communication avec la personne ayant passé cette commande" in spoken


def test_yes_opens_the_confirmation_after_identity(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    assert c.say("Oui.").decision.kind is K.ASK_IDENTITY
    assert c.state.deferred_request.intent is I.CONFIRMER_COMMANDE and c.writes == []
    c.say("Commande 1042, Sara Benali, code postal 20250.")
    assert "confirme la commande 1042" in c.say("Oui, exact.").reply
    c.say("Oui.")
    assert c.writes == [("confirmer", 1042)]


@pytest.mark.parametrize("text", ["Non.", "Non, c'est son mari.", "Ce n'est pas moi."])
def test_no_discloses_nothing_and_asks_for_the_person(tmp_path, scratch, text):  # noqa: F811
    c = Call(tmp_path, scratch)
    reply = c.say(text)
    assert "passer le téléphone" in reply.reply and "1042" not in reply.reply and c.state.deferred_request is None
    assert "Pour confirmer votre commande" in c.say("Allô, oui c'est moi.").reply


def test_person_away_gets_no_false_callback(tmp_path, scratch):  # noqa: F811
    reply = Call(tmp_path, scratch).say("Elle n'est pas là, elle est au travail.").reply
    assert "ne peux pas programmer de rappel" in reply and "9 heures à 19 heures" in reply


def test_ambiguous_answer_is_never_an_identity_confirmation(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    reply = c.say("Euh, peut-être.")
    assert CONTACT_QUESTION in reply.reply and c.state.deferred_request is None and c.conv.memory.contact is None


def test_silence_after_the_greeting_repeats_the_question_a_limited_number_of_times(tmp_path):
    c = Call(tmp_path)
    first, second, third = c.conv.silent(), c.conv.silent(), c.conv.silent()
    assert CONTACT_QUESTION in first and CONTACT_QUESTION in second and "pause" in third


def test_a_direct_request_after_the_greeting_is_handled_normally(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    assert c.say("Je voudrais annuler ma commande 1042.").decision.kind is K.ASK_IDENTITY
    assert c.state.deferred_request.intent is I.ANNULER_COMMANDE and c.conv.memory.contact is True
