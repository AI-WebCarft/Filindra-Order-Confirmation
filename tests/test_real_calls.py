"""Défauts relevés dans les deux appels au vrai microphone du 20/12/2026 (From Scratch puis Whisper)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from agent import evidence as ev  # noqa: E402
from tests.test_agent import I, K, S, Says, call  # noqa: E402,F401
from voice_secretary.stt.scratch_decoder import Decoder, Reading  # noqa: E402
from voice_secretary.stt.scratch_guided import CORPUS, GuidedScratchSTT, split_at_pauses  # noqa: E402

IDENTITY = ["numero_commande", "nom", "code_postal"]


@pytest.mark.parametrize("text", ["Non, non, c'est Sara, Benali.", "On ne sait... Sara, Benali.", "Non, c'est Sara Benali."])
def test_name_after_a_hesitation_is_kept(text):
    assert ev.identity(ev.clean_transcript(text), None, ["nom", "code_postal"]).name == "Sara Benali"


@pytest.mark.parametrize("text", ["Non, merci, madame.", "Non, non.", "Oui, oui, voilà."])
def test_no_name_is_invented_from_fillers(text):
    assert ev.identity(text, None, ["nom", "code_postal"]).name is None


@pytest.mark.parametrize("text", ["Je voudrais obtenir des informations sur ma commande.",
                                  "bonjour je voudrais benire tes informations sur ma commande",
                                  "bonjour je voudrais benir des informations sur la commande",
                                  "Je souhaite connaître la date prévue de livraison.",
                                  "Je souhaite qu'en être la date prévue de l'évasion."])
def test_asking_for_information_never_becomes_a_confirmation(call, text):  # noqa: F811
    turn = call.say(text, Says(I.CONFIRMER_COMMANDE))
    assert turn.decision.kind is K.ASK_IDENTITY and "confirmer votre commande" not in turn.reply
    call.identify()
    assert not call.writes


def test_a_garbled_sentence_is_not_a_change_of_quantity(call):  # noqa: F811
    turn = call.say("je souhais deux cent tre la de rue de marraison", Says(I.MODIFIER_COMMANDE, .94, nouvelle_valeur="marraison"))
    assert turn.decision.kind is not K.ASK_IDENTITY and call.state.deferred_request is None


def test_yes_to_the_only_article_keeps_the_request(call):  # noqa: F811
    call.say("je voudrais modifier la quantité, deux téléphones", Says(I.MODIFIER_COMMANDE))
    call.say("commande 1042, Sara Benali, code postal 20250", Says(I.FOURNIR_IDENTITE))
    asked = call.say("oui", Says(I.AFFIRMER))
    assert "asque audio" in asked.reply and not call.writes
    again = call.say("oui", Says(I.AFFIRMER))
    assert again.decision.kind is K.CONFIRMATION_REQUIRED and not call.writes       # l'action reste à confirmer


def test_change_asked_before_identity_is_not_lost(call):  # noqa: F811
    call.say("je voudrais changer la quantité", Says(I.MODIFIER_COMMANDE))
    call.identify()
    assert call.say("deux", Says(I.FOURNIR_IDENTITE)).decision.kind is K.CONFIRMATION_REQUIRED


def test_an_unsure_name_is_asked_again(call):  # noqa: F811
    call.say("je veux annuler ma commande", Says(I.ANNULER_COMMANDE))
    text = "le numéro de commande est 1042 et le code postal c'est 20250 elle heur"
    call.say(text, Says(I.FOURNIR_IDENTITE, nom="elle heur"), name_sure=False)
    assert S.NOM.value not in call.state.identity_slots and call.state.identity_slots["numero_commande"] == "1042"


# ---------------------------------------------------------------------- From Scratch : longues réponses avec pauses
def speech(*seconds, pause=.8, sr=16000):
    rng, parts = np.random.default_rng(0), [np.zeros(sr // 2)]
    for s in seconds:
        parts += [rng.standard_normal(int(s * sr)) * .1, np.zeros(int(pause * sr))]
    x = np.concatenate(parts)
    return (x + rng.standard_normal(x.size) * .001).astype(np.float32)


def test_a_long_answer_is_cut_at_its_pauses():
    parts = split_at_pauses(speech(1.5, 2, 2), 16000)
    assert len(parts) == 3 and all(1.4 < p.size / 16000 < 2.8 for p in parts)


def test_digits_said_one_by_one_stay_together():
    assert len(split_at_pauses(speech(1.5, .3, .3, .3, .3, .3), 16000)) == 2


@pytest.mark.parametrize("x", [speech(2), np.zeros(16000, np.float32), np.random.default_rng(1).standard_normal(48000).astype(np.float32)])
def test_nothing_to_cut(x):
    assert len(split_at_pauses(x, 16000)) == 1


class Parts(GuidedScratchSTT):
    """Le découpage seul : une lecture dictée par morceau, sans réseau."""

    def __init__(self, *readings):
        self.name, self.sample_rate, self.readings, self.asked = "stt-scratch", 16000, list(readings), []
        self.decoder = type("D", (), {"use_names": lambda *a: None, "read": self._read})()

    def _read(self, lp, expected=()):
        self.asked.append(tuple(expected))
        return self.readings.pop(0)

    def _log_probs(self, signal):
        return signal


def test_every_part_is_read_and_a_refused_one_is_left_out():
    stt = Parts(Reading("je m'appelle sara benali", .6, True), Reading("", .1, False, True), Reading("vingt mille", .5, True))
    got = stt.transcribe_expecting(speech(2, 2, 2), 16000, IDENTITY)
    assert got.text == "je m'appelle sara benali. vingt mille" and stt.last_reading.guided and not stt.readings


def test_outside_identity_a_sentence_is_never_cut():
    """« je ne veux pas » … « annuler » : perdre un morceau changerait le sens."""
    stt = Parts(Reading("je ne veux pas annuler", .6))
    assert stt.transcribe_expecting(speech(2, 2), 16000, ()).text == "je ne veux pas annuler"


@pytest.mark.parametrize("said, asked", [
    ("mon numéro de commande est mille quarante deux", "numero_commande"), ("le numéro de commande c'est mille cinquante quatre", "numero_commande"),
    ("et mon code postal est vingt mille deux cent cinquante", "code_postal"), ("alors je m'appelle sara benali", "nom"),
    ("non c'est sara benali", "nom")])
def test_usual_wordings_are_known(said, asked):
    from tests.test_scratch_guided import heard
    d = Decoder(CORPUS)
    d.use_names(["Sara", "Omar"], ["Benali", "Ziani"])
    reading = d.read(heard(said), [asked])
    assert reading.text == said and reading.guided


def test_giving_another_information_is_not_a_failed_postal_code(call):  # noqa: F811
    call.say("je veux annuler ma commande", Says(I.ANNULER_COMMANDE))
    call.say("Numéro de commande, c'est 1042.", Says(I.FOURNIR_IDENTITE))
    reply = call.say("Non, non, c'est Sara, Benali.", Says(I.NIER)).reply
    assert "code postal" in reply and "n'arrive pas" not in reply and call.conv.memory.tries["code_postal"] == 0
