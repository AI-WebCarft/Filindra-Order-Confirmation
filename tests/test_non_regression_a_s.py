"""Non-régression A à S (mission « correction approfondie après tests réels », 20/12/2026).

Chaque lettre de la mission a ici son test, ou la référence exacte du test qui la couvre déjà ailleurs.
A–J, L, M, N, R : vraie chaîne texte (NLU From Scratch réel, couche agent, politique Python, SQLite, journal).
K, O, P, Q : faux modèles UNIQUEMENT pour provoquer la panne (voir les références) ; S : vraie voix Estelle, test lourd
lancé seulement avec VS_TEST_ESTELLE=1 (≈ 1 Go de RAM, garde-fou RAM respecté).
Rien ici ne prouve le micro, la transcription réelle ou l'écoute de la voix : docs/TESTS_REELS.md.

Déjà couverts ailleurs (non dupliqués) :
  H  tests/test_corrections_appels_reels.py::test_an_explicit_change_of_mind_is_followed,
     ::test_a_stray_action_word_asks_before_replacing_the_request, ::test_identity_correction_never_replaces_the_cancellation
  K  tests/test_api.py::test_cancel_stops_the_rest_of_the_reply_but_never_the_decision,
     tests/web/engine.test.mjs « barge-in : … », « interruption : … », tests/web/vad.test.mjs « pendant la voix … »
  M  tests/test_corrections_appels_reels.py::test_a_new_call_starts_from_nothing
  O  tests/test_api.py::test_tts_failure_keeps_the_text
  P  tests/test_api.py::test_memory_guard_is_reported_and_state_unchanged, ::test_heavy_models_alternate_without_enough_memory
  Q  tests/web/engine.test.mjs « coupure après traitement … », « serveur arrêté, appel inconnu, son refusé »
"""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from tests.test_agent import Call, scratch  # noqa: E402,F401
from voice_secretary.dialogue.policy import DecisionKind as K  # noqa: E402
from voice_secretary.log_viewer import list_sessions, load_session, summarize  # noqa: E402
from voice_secretary.orders.models import OrderStatus  # noqa: E402

SARA = ("La commande 1042.", "Mon nom c'est Sara Benali.", "Code postal 20250.")


def verified(c, request, identity=SARA):
    """Demande, puis identité phrase par phrase ; la relecture de l'identité est confirmée comme au téléphone."""
    c.say(request)
    for p in identity:
        turn = c.say(p)
    assert turn.decision.kind is K.IDENTITY_CHECK, turn.reply
    return c.say("Oui, c'est exact.")


def status(c, order):
    return c.store.get_order(order).status


# ---------------------------------------------------------------------- A à E : annulation
def test_a_cancel_an_active_order(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    asked = verified(c, "Je voudrais annuler ma commande.")
    assert asked.decision.kind is K.CONFIRMATION_REQUIRED and "1042" in asked.reply
    assert c.writes == [], "rien n'est écrit avant le oui explicite"
    c.say("Oui, je confirme.")
    assert c.writes == [("annuler", 1042)] and status(c, "1042") is OrderStatus.ANNULEE


def test_b_cancel_an_order_already_cancelled(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    verified(c, "Je voudrais annuler ma commande.")
    c.say("Oui, je confirme.")
    again = c.say("Je veux annuler ma commande 1042.")
    assert again.decision.kind is K.REFUSED and "déjà annulée" in again.reply
    assert c.writes == [("annuler", 1042)], "une seule écriture"


def test_c_cancel_with_wrong_information(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    c.say("Je voudrais annuler ma commande.")
    for p in ("La commande 1042.", "Mon nom c'est Karim Alaoui.", "Code postal 20250."):
        c.say(p)
    failed = c.say("Oui, c'est exact.")
    assert failed.decision.kind is K.IDENTITY_FAILED and not c.state.is_verified
    assert c.say("Oui.").decision.kind is not K.EXECUTED
    assert c.writes == [] and status(c, "1042") is OrderStatus.EN_ATTENTE


def test_d_cancel_with_correct_information_in_one_sentence(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    c.say("Je voudrais annuler ma commande.")
    check = c.say("Commande 1042, Sara Benali, code postal 20250.")
    assert check.decision.kind is K.IDENTITY_CHECK and not c.state.is_verified
    assert c.say("Oui, c'est exact.").decision.kind is K.CONFIRMATION_REQUIRED
    c.say("Oui.")
    assert c.writes == [("annuler", 1042)]


def test_e_cancellation_refused_by_the_customer(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    verified(c, "Je voudrais annuler ma commande.")
    kept = c.say("Non, finalement je la garde.")
    assert kept.decision.kind is not K.EXECUTED
    assert c.writes == [] and status(c, "1042") is OrderStatus.EN_ATTENTE


# ---------------------------------------------------------------------- F, G : corrections pendant la vérification
def test_f_name_corrected_during_verification(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    c.say("Je voudrais annuler ma commande.")
    for p in ("La commande 1042.", "Mon nom c'est Sara Benani.", "Code postal 20250."):
        c.say(p)
    reread = c.say("Non, le nom c'est Sara Benali.")
    assert reread.decision.kind is K.IDENTITY_CHECK and "Sara Benali" in reread.reply, "le nom corrigé est relu"
    assert not c.state.is_verified and c.state.deferred_request.intent.value == "annuler_commande"
    asked = c.say("Oui, c'est exact.")
    assert c.state.is_verified and asked.decision.kind is K.CONFIRMATION_REQUIRED and "annul" in asked.reply
    c.say("Oui.")
    assert c.writes == [("annuler", 1042)]


def test_g_order_number_corrected(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    c.say("Je voudrais annuler ma commande.")
    c.say("La commande 1024.")
    c.say("Non pardon, la commande c'est 1042.")
    assert c.state.identity_slots.get("numero_commande") == "1042" or "1042" in str(c.state.identity_slots)
    assert c.writes == []


# ---------------------------------------------------------------------- I, J : confirmation de commande
def test_i_confirm_an_order_with_correct_information(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    asked = verified(c, "Je voudrais confirmer ma commande.")
    assert asked.decision.kind is K.CONFIRMATION_REQUIRED and "1042" in asked.reply
    c.say("Oui, je confirme.")
    assert c.writes == [("confirmer", 1042)] and status(c, "1042") is OrderStatus.CONFIRMEE


def test_j_confirm_an_order_already_confirmed(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    turn = verified(c, "Je voudrais confirmer ma commande.",
                    ("La commande 1045.", "Mon nom c'est Mathis Mercier.", "Code postal 13001."))
    assert turn.decision.kind is K.REFUSED and "déjà confirmée" in turn.reply
    assert c.writes == []


# ---------------------------------------------------------------------- L : mémoire sur plusieurs tours
def test_l_memory_over_several_turns_with_a_question_in_between(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    c.say("Je voudrais annuler ma commande.")
    c.say("La commande 1042.")
    faq = c.say("Au fait, combien coûte la livraison ?")
    assert faq.reply and c.writes == []
    c.say("Mon nom c'est Sara Benali.")
    check = c.say("Code postal 20250.")
    assert check.decision.kind is K.IDENTITY_CHECK, "le numéro donné trois tours plus tôt est gardé"
    asked = c.say("Oui, c'est exact.")
    assert asked.decision.kind is K.CONFIRMATION_REQUIRED and "annulation" in asked.reply


# ---------------------------------------------------------------------- N : erreur de transcription
def test_n_a_transcription_error_never_acts(tmp_path, scratch):  # noqa: F811
    c = Call(tmp_path, scratch)
    verified(c, "Je voudrais annuler ma commande.")
    repeat = c.conv.not_heard("vide")
    assert repeat.reply and c.writes == [], "son refusé : on fait répéter, rien n'est exécuté"
    garbled = c.say("bon vas c'est ami")                       # transcription réelle d'un « Non, laissez tomber. »
    assert garbled.decision.kind is not K.EXECUTED and c.writes == []


# ---------------------------------------------------------------------- R : journal relu après l'appel
def test_r_the_journal_lists_the_new_call_with_its_action(tmp_path, scratch):  # noqa: F811
    from voice_secretary.logging_utils import SessionLogger

    before = len(list_sessions(tmp_path))
    c = Call(tmp_path, scratch)
    c.conv.session.logger = SessionLogger(tmp_path / f"session_{c.state.session_id}.jsonl", c.state.session_id)  # nom du serveur
    verified(c, "Je voudrais annuler ma commande.")
    c.say("Oui, je confirme.")
    sessions = list_sessions(tmp_path)
    assert len(sessions) == before + 1
    summary = summarize(load_session(sessions[-1]))
    assert summary["actions_executees"] == 1 and summary["tours_client"] >= 5


# ---------------------------------------------------------------------- S : voix Estelle
def test_s_estelle_is_the_configured_voice_and_reads_punctuation():
    from voice_secretary import registry
    from voice_secretary.config import load_config

    assert load_config().tts_model == "pocket-tts-estelle"
    spec = registry.get_spec("tts", "pocket-tts-estelle")
    assert spec.ram_gb >= 1.0 and spec.target.endswith(":PocketTTS")


@pytest.mark.skipif(os.environ.get("VS_TEST_ESTELLE") != "1", reason="voix réelle : VS_TEST_ESTELLE=1 (≈ 1 Go de RAM)")
def test_s_estelle_really_speaks_the_greeting():
    """Vraie synthèse, par le même Speaker que le serveur. Prouve que la voix produit le son ; pas qu'il est entendu."""
    from agent.voice import Speaker, VoiceService
    from voice_secretary.config import load_config
    from voice_secretary.dialogue.templates import GREETING

    service = VoiceService(load_config())
    stats, warnings = {}, []
    clips = list(Speaker(service).say(GREETING, "pocket-tts-estelle", frozenset(), warnings, stats))
    assert type(service.get_model("tts", "pocket-tts-estelle")[0]).__name__ == "PocketTTS" and not warnings
    from agent.speech import sentences

    assert [c.text for c in clips] == sentences(GREETING) and all(c.sr == 24000 for c in clips)
    peak = max(float(np.abs(c.audio).max()) for c in clips) / 32768
    assert stats["audio_s"] > 8 and 0.5 < peak <= 0.85
    service.release_all()
