"""Règles de l'appel : essais d'identité, informations gardées, conseillers, horaires, silence, son, journaux."""

import datetime as dt
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from tests.test_agent import FAQ_FR, Call, Says, call, scratch  # noqa: E402,F401
from tests.test_api import api, make_api, wav  # noqa: E402,F401
from voice_secretary.dialogue.policy import DecisionKind as K  # noqa: E402
from voice_secretary.logging_utils import SessionLogger, purge_logs  # noqa: E402
from voice_secretary.nlu.base import Intent as I  # noqa: E402
from voice_secretary.opening_hours import advisors_now, advisors_open, next_opening  # noqa: E402
from voice_secretary.orders.store import ORDER_LOCK_SECONDS, OrderStore  # noqa: E402

ID, YES, NO, OFF = Says(I.FOURNIR_IDENTITE), Says(I.AFFIRMER), Says(I.NIER), Says(I.HORS_SUJET)
WRONG = ("commande 1042, Karim Alaoui, code postal 10000", "le nom est Omar Ziani", "le code postal est 10001")


def fail(c, text):
    c.say(text, ID)
    return c.say("oui", YES)


# ---------------------------------------------------------------------- essais de sécurité
def test_three_confirmed_failures_then_lock(call):  # noqa: F811
    replies = [fail(call, text) for text in WRONG]
    assert [r.decision.kind for r in replies] == [K.IDENTITY_FAILED, K.IDENTITY_FAILED, K.LOCKED]
    assert "Il vous reste 2 essais" in replies[0].reply and "Il vous reste 1 essai." in replies[1].reply
    call.say("commande 1042, Sara Benali, code postal 20250", ID)
    assert not call.state.is_verified and call.writes == []


def test_the_wrong_field_is_never_revealed(tmp_path):
    """Même réponse, quel que soit le champ faux."""
    said = {fail(Call(tmp_path), text).reply for text in (
        "commande 1043, Sara Benali, code postal 20250", "commande 1042, Omar Ziani, code postal 20250",
        "commande 1042, Sara Benali, code postal 10000", "commande 9999, Sara Benali, code postal 20250")}
    assert len(said) == 1


def test_nothing_is_checked_before_the_client_confirms(call):  # noqa: F811
    for text in WRONG * 2:
        assert "Est-ce exact" in call.say(text, ID).reply
    assert call.state.verification_failures == 0 and not call.state.is_verified


def test_transcription_errors_cost_no_attempt(call):  # noqa: F811
    call.say("je veux annuler la commande 1042", Says(I.ANNULER_COMMANDE))
    for text in ("Sara", "code postal 2025", "blabla", "euh", "zéro"):
        call.say(text, ID)
    for _ in range(3):
        call.conv.not_heard("vide")
    assert call.state.verification_failures == 0 and not call.state.is_locked


def test_correct_information_is_kept_after_a_failure(call):  # noqa: F811
    fail(call, "commande 1042, Sara Benali, code postal 10000")
    read = call.say("le code postal est 20250", ID).reply
    assert "1042" in read and "Sara Benali" in read and "2 0 2 5 0" in read
    call.say("oui", YES)
    assert call.state.is_verified


@pytest.mark.parametrize("heard", ["ex", "exat"])
def test_a_stray_word_during_the_read_back_never_replaces_the_name(call, heard):  # noqa: F811
    """« Oui, c'est exact » transcrit « ex » : ni un nom, ni un accord, ni un essai perdu."""
    call.say("commande 1042, sara benali, code postal 20250", ID)
    reply = call.say(heard, ID).reply
    assert "Sara Benali" in reply and f"nom de {heard}" not in reply and not call.state.is_verified
    assert call.state.verification_failures == 0
    call.say("oui", YES)
    assert call.state.is_verified


@pytest.mark.parametrize("fix", ["non, Idrissi", "le nom est Idrissi", "je m'appelle Idrissi"])
def test_a_single_name_is_still_accepted_when_the_client_corrects_it(call, fix):  # noqa: F811
    call.say("commande 1042, Sara Benali, code postal 20250", ID)
    assert "au nom de Idrissi" in call.say(fix, ID).reply


def test_client_can_refuse_the_read_back_and_fix_one_field(call):  # noqa: F811
    call.say("commande 1042, Sarah Benami, code postal 20250", ID)
    asked = call.say("non", NO)
    assert asked.decision.kind is K.IDENTITY_CORRECTION and call.state.verification_failures == 0
    read = call.say("le nom est Sara Benali", ID).reply
    assert "Sara Benali" in read and "1042" in read
    call.say("oui", YES)
    assert call.state.is_verified


def test_same_wrong_identity_is_counted_once(call):  # noqa: F811
    fail(call, WRONG[0])
    again = fail(call, WRONG[0])
    assert call.state.verification_failures == 1 and "les mêmes informations" in again.reply


def test_lock_survives_hanging_up(tmp_path, monkeypatch):
    seed, db = ROOT / "data" / "orders" / "orders_seed.json", tmp_path / "orders.sqlite"

    def new_call():
        c = Call(tmp_path)
        c.store.close()
        c.store = c.conv.session.store = c.conv.session.policy.store = c.conv.composer.store = OrderStore.open(seed, db)
        return c

    for text in WRONG:
        fail(new_call(), text if "commande" in text else f"commande 1042, {'Omar Ziani' if 'Omar' in text else 'Ali Amrani'}, code postal 10001")
    c = new_call()
    assert fail(c, "commande 1042, Sara Benali, code postal 20250").decision.kind is K.LOCKED and not c.state.is_verified
    now = time.time()
    monkeypatch.setattr("voice_secretary.orders.store.time.time", lambda: now + ORDER_LOCK_SECONDS + 1)
    new_call().identify()


def test_repeated_misunderstanding_changes_method_and_ends(call):  # noqa: F811
    call.conv.memory.voice = True
    call.say("commande 1042, Sara Benali", ID)
    replies = [call.say("deux deux", ID).reply for _ in range(4)]
    assert len(set(replies)) >= 3 and "clavier" in replies[2] and call.conv.help == "keyboard"
    assert any("conseillers humains" in r for r in replies) and call.state.verification_failures == 0


def test_spelled_name_is_understood(call):  # noqa: F811
    call.say("commande 1042, code postal 20250", ID)
    assert "Benali" in call.say("B, E, N, A, L, I", ID).reply


# ---------------------------------------------------------------------- conseiller humain et horaires
@pytest.mark.parametrize("text", ["Passez-moi un humain.", "Je veux parler à quelqu'un.", "Je voudrais parler à un conseiller",
                                  "Est-ce que je peux avoir un vrai conseiller ?", "transférez-moi à un agent"])
def test_asking_for_a_person_is_never_a_modification(tmp_path, scratch, text):  # noqa: F811
    for identified in (False, True):
        c = Call(tmp_path, scratch)
        if identified:
            c.identify()
        reply = c.say(text).reply
        assert "du lundi au samedi, de 9 heures à 19 heures" in reply and c.writes == []
        assert c.state.pending_action is None and c.state.deferred_request is None
        assert not any(w in reply.lower() for w in ("je vous transfère", "je vous passe", "a été prévenu", "va vous rappeler"))


@pytest.mark.parametrize("when, is_open, next_day", [
    ("2026-12-19 10:00", True, "lundi"), ("2026-12-19 19:00", False, "lundi"), ("2026-12-20 11:00", False, "demain"),
    ("2026-12-21 08:59", False, "aujourd'hui"), ("2026-12-21 09:00", True, "demain"), ("2026-12-21 18:59", True, "demain")])
def test_advisor_hours(when, is_open, next_day):
    now = dt.datetime.fromisoformat(when)
    assert advisors_open(now) is is_open and next_opening(now) == next_day
    assert ("ne sont pas disponibles" in advisors_now(now)) is not is_open


def test_assistant_works_at_any_hour(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    c.conv.composer.clock = lambda: dt.datetime(2026, 12, 20, 3, 0)              # dimanche, 3 h du matin
    assert c.conv.memory.last_reply.startswith("Bonjour !!!") and "Filindra" in c.conv.memory.last_reply   # accueil demandé
    hours = c.say("quels sont vos horaires ?").reply
    assert "24 heures sur 24" in hours and "9 heures à 19 heures" in hours
    c.identify()
    c.say("je veux annuler la commande 1042")
    c.say("oui")
    assert c.writes == [("annuler", 1042)]


# ---------------------------------------------------------------------- silence et son
def test_silence_prompts_then_pause(call):  # noqa: F811
    turns = call.state.turn_index
    first, second, third = call.conv.silent(), call.conv.silent(), call.conv.silent()
    assert "toujours là" in first and "clavier" in second and len({first, second, third}) == 3
    assert call.conv.help == "pause" and call.state.turn_index == turns and call.state.verification_failures == 0
    call.say("bonjour", Says(I.SALUTATION))
    assert call.conv.help is None


def test_silence_keeps_the_question_but_confirms_nothing(call):  # noqa: F811
    call.identify()
    call.say("annuler", Says(I.ANNULER_COMMANDE))
    call.conv.silent()
    assert call.writes == [] and call.state.pending_action is not None
    call.say("oui", YES)
    assert call.writes == [("annuler", 1042)]


def test_silence_endpoint_speaks(api):  # noqa: F811
    sid, _ = api.start()
    events = api.events(api.client.post(f"/api/sessions/{sid}/silence"))
    assert "toujours là" in events[-1]["view"]["reply"] and events[-1]["view"]["audio_urls"]
    for _ in range(2):
        events = api.events(api.client.post(f"/api/sessions/{sid}/silence"))
    assert events[-1]["view"]["help"] == "pause"


def test_bad_sound_is_handled_step_by_step(call):  # noqa: F811
    call.conv.memory.voice = True
    said = [call.conv.not_heard("vide").reply for _ in range(4)]
    assert "pas bien entendu" in said[0] and "plus près du micro" in said[1] and "clavier" in said[2]
    assert "en pause" in said[3] and call.conv.help == "pause"


# ---------------------------------------------------------------------- journaux et outils
def test_old_logs_are_removed_and_recent_ones_kept(tmp_path):
    old, recent, other = (tmp_path / n for n in ("session_a.jsonl", "session_b.jsonl", "notes.jsonl"))
    for p in (old, recent, other):
        p.write_text("{}\n", encoding="utf-8")
    for p in (old, other):
        os.utime(p, (time.time() - 40 * 86400,) * 2)
    assert purge_logs(tmp_path, 0) == 0 and purge_logs(tmp_path, 30) == 1
    assert not old.exists() and recent.exists() and other.exists()


def test_redaction_covers_dictated_codes_only(tmp_path):
    logger = SessionLogger(tmp_path / "s.jsonl", "s")
    logger.log("nlu_result", text="Sara, 2 0 2 5 0 ou 20 250, commande 1042, 120250", result=None)
    logger.redact({"20250": "[code postal]", "Sara": "[nom]"})
    log = logger.path.read_text(encoding="utf-8")
    assert "[nom], [code postal] ou [code postal], commande 1042, 120250" in log


def test_reset_keeps_a_copy(tmp_path):
    import importlib.util

    spec = importlib.util.spec_from_file_location("reset_orders", ROOT / "tools" / "reset_orders.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    seed, db = ROOT / "data" / "orders" / "orders_seed.json", tmp_path / "orders.sqlite"
    store = OrderStore.open(seed, db)
    store._conn.execute("UPDATE orders SET status='annulee' WHERE order_id=1042")
    store._conn.commit()
    store.close()
    copy = tool.reset(db, seed)
    status = [(s := OrderStore(p)).get_order(1042).status.value for p in (db, copy)]
    assert status == ["en_attente", "annulee"]
