"""Noms et codes postaux mal transcrits : défauts relevés au premier appel au vrai microphone (19/12/2026)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from agent.evidence import clean_transcript, identity  # noqa: E402
from agent.voice import NameHints  # noqa: E402
from tests.test_api import api, make_api, wav  # noqa: E402,F401

CUSTOMERS = [{"first_name": "Sara", "last_name": "Benali"}, {"first_name": "Omar", "last_name": "Ziani"}]


@pytest.mark.parametrize("text, code", [
    ("Sara Benali, et le code postal C20250.", "20250"), ("le code postal c20250", "20250"),
    ("le code postal C40 000.", "40000"), ("code postal C-20 000.", "20000"), ("code postal 59 000.", "59000"),
    ("2 héros, 2, 5 héros.", "20250"),
    ("De, Zéro, De, Cinq, Zéro.", "20250"), ("Deux, zéro, deux, cinq, zéro.", "20250"),
])
def test_postal_code_glued_to_c_est(text, code):
    assert identity(clean_transcript(text), None, ["nom", "code_postal"]).postal == (code,)


@pytest.mark.parametrize("text, name", [
    ("Omar, Ziani.", "Omar Ziani"), ("Non, merci.", None), ("Bonjour, Sara.", "Sara"), ("Oui, madame.", None),
    ("Sara, Benali, 202, 5, 5.", "Sara Benali"),
])
def test_comma_inside_a_name(text, name):
    assert identity(clean_transcript(text), None, ["nom"]).name == name


class Whisper:
    """Même forme que WhisperSTT : `transcribe` appelle `self.model.generate`."""

    class Model:
        def generate(self, **kw):
            return kw

    def __init__(self, hinted="Sara Benali."):
        self.model, self.hinted, self.seen = self.Model(), hinted, []
        self.processor = SimpleNamespace(get_prompt_ids=lambda text, return_tensors: text)

    def transcribe(self, signal, sr):
        kw = self.model.generate(language="fr")
        self.seen.append(kw.get("prompt_ids"))
        return SimpleNamespace(text=self.hinted if "prompt_ids" in kw else "S'arrot.")


def test_names_are_given_as_context_then_removed():
    stt = Whisper()
    assert NameHints(CUSTOMERS).transcribe(stt, np.zeros(10), 16000).text == "Sara Benali."
    assert "Prénoms : Omar, Sara." in stt.seen[0] and "Noms : Benali, Ziani." in stt.seen[0]
    assert "generate" not in vars(stt.model)
    assert stt.transcribe(None, 16000).text == "S'arrot."


def test_copied_list_never_reaches_the_client():
    stt = Whisper(hinted="Noms : Benali, Ziani.")
    assert NameHints(CUSTOMERS).transcribe(stt, np.zeros(10), 16000).text == "S'arrot."
    assert len(stt.seen) == 2


def test_method_is_restored_after_an_error():
    stt = Whisper()
    stt.transcribe = lambda *_: 1 / 0
    with pytest.raises(ZeroDivisionError):
        NameHints(CUSTOMERS).transcribe(stt, np.zeros(10), 16000)
    assert "generate" not in vars(stt.model)


def test_hints_only_when_the_name_is_expected(api, monkeypatch):  # noqa: F811
    used = []
    real = api.calls.names.transcribe
    monkeypatch.setattr(api.calls.names, "transcribe", lambda *a: used.append(a[3]) or real(*a))
    sid, _ = api.start()
    api.speak(sid, wav())
    api.calls._calls[sid].conversation.memory.expected = ["nom"]
    api.speak(sid, wav())
    assert used == [(), ("nom",)]
    stt = Whisper()
    NameHints(CUSTOMERS).transcribe(stt, np.zeros(10), 16000, ("code_postal",))
    assert stt.seen == [None]


def test_after_a_refusal_the_number_is_not_quoted_and_the_keyboard_is_offered(api):  # noqa: F811
    sid, _ = api.start()
    api.calls._calls[sid].conversation.memory.voice = True
    reply = lambda events: next(e["text"] for e in events if e["type"] == "reply")  # noqa: E731
    api.say(sid, "Je veux annuler la commande 1042")
    assert "Robin Dupont" in reply(api.say(sid, "Robin Dupont, 20250"))
    refused = reply(api.say(sid, "oui"))
    assert "Il vous reste 2 essais" in refused and "bouton clavier" in refused and refused.endswith("?")
    again = reply(api.say(sid, "blabla blibli blublu truc machin"))
    assert "1042" not in again, again


def test_incomplete_postal_code_costs_no_attempt(api):  # noqa: F811
    sid, _ = api.start()
    api.say(sid, "Je veux annuler la commande 1042")
    api.say(sid, "Sara Benali, code postal 2250")
    assert api.calls._calls[sid].session.state.verification_failures == 0


def test_truncated_order_number_is_asked_again(api):  # noqa: F811
    """« mille quarante-deux » transcrit « mi 40 peu » : ce n'est pas la commande 40."""
    sid, _ = api.start()
    events = api.say(sid, "Je voudrais annuler la commande mi 40 peu.")
    text = next(e["text"] for e in events if e["type"] == "reply")
    assert "40" not in text and "chiffre par chiffre" in text
    text = next(e["text"] for e in api.say(sid, "1 0 4 2") if e["type"] == "reply")
    assert "j'ai noté la commande 1042" in text
    deferred = api.calls._calls[sid].session.state.deferred_request
    assert deferred.intent.value == "annuler_commande" and list(deferred.slots.values()) == ["1042"]


@pytest.mark.parametrize("text", ["Deux de ces articles.", "Un de deux.", "De rien, merci.", "Un, deux.", "De la part de Sara."])
def test_ordinary_words_are_not_read_as_digits(text):
    assert not any(c.isdigit() for c in clean_transcript(text).replace("2", "").replace("1", ""))
    assert identity(clean_transcript(text), None, ["nom", "code_postal"]).postal == ()


def test_first_complete_call_with_the_real_microphone(api):  # noqa: F811
    """Transcriptions exactes de Whisper pendant l'appel réel du 19/12/2026 : le nom donné en premier est gardé."""
    reply = lambda text: next(e["text"] for e in api.say(sid, text) if e["type"] == "reply")  # noqa: E731
    sid, _ = api.start()
    api.calls._calls[sid].conversation.memory.voice = True
    assert "annuler la commande 1042" in reply("Je voudrais annuler la commande 104-2.")
    again = reply("Sara, Benali, 202, 5, 5.")
    assert "votre code postal" in again and "votre nom" not in again
    assert again.count("chiffre par chiffre") <= 1 and "chiffre" in again
    assert "Sara Benali, code postal 2 0 2 5 0. Est-ce exact" in reply("De, Zéro, De, Cinq, Zéro.")
    assert "identité est vérifiée" in reply("Oui, c'est exact.")
    assert "est annulée" in reply("Oui, je confirme.")
