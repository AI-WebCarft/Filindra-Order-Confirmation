"""Pipeline vocal et service de l'interface, avec des modèles simulés (aucun téléchargement)."""

import numpy as np
import pytest

from tests.conftest import SARA, nlu as proposal
from voice_secretary.audio import resample, to_mono_float32
from voice_secretary.nlu.base import Intent as I, NLUModel
from voice_secretary.registry import ModelNotAvailableError
from voice_secretary.service import VoiceSecretaryService
from voice_secretary.stt.base import STTModel, STTResult
from voice_secretary.text.normalize import normalize_spoken_numbers
from voice_secretary.tts.base import TTSModel
from voice_secretary.tts.mms_tts import prepare_text, split_sentences


class FakeSTT(STTModel):
    name = "fake-stt"

    def __init__(self, texts):
        super().__init__()
        self.texts = texts if isinstance(texts, list) else list(texts)   # liste partagée possible

    def transcribe(self, audio, sr):
        self.validate_audio(audio, sr)
        return STTResult(self.texts.pop(0), audio.size / sr, self.name)


class KeywordNLU(NLUModel):
    """Compréhension simulée par mots-clés (suffisante pour tester l'enchaînement)."""

    name = "fake-nlu"

    def understand(self, text, state):
        if "annuler" in text:
            return proposal(I.ANNULER_COMMANDE)
        if "1042" in text:
            return proposal(I.FOURNIR_IDENTITE, **SARA)
        if text.startswith("oui"):
            return proposal(I.AFFIRMER)
        return proposal(I.HORS_SUJET)


class FakeTTS(TTSModel):
    name = "fake-tts"

    def __init__(self, fail=False):
        super().__init__()
        self.fail = fail

    def synthesize(self, text):
        if self.fail:
            raise RuntimeError("TTS en panne")
        return np.zeros(800, dtype=np.float32), 16000


def make_service(tmp_path, stt_texts=(), tts_fail=False, unavailable=()):
    from voice_secretary.config import load_config
    import dataclasses

    cfg = dataclasses.replace(load_config(), logs_dir=tmp_path, orders_db=tmp_path / "orders.sqlite")
    loaded = []
    texts = list(stt_texts)          # partagé : le STT peut être déchargé puis rechargé entre deux tours

    def factory(kind, name):
        loaded.append((kind, name))
        if name in unavailable:
            raise ModelNotAvailableError(f"{name} pas encore implémenté.")
        return {"stt": lambda: FakeSTT(texts), "nlu": KeywordNLU,
                "tts": lambda: FakeTTS(tts_fail)}[kind]()

    svc = VoiceSecretaryService(cfg, factory, available_gb=lambda: 100.0)
    return svc, loaded


def test_commands_survive_the_call_and_calls_stay_separate(tmp_path):
    """Une base de commandes commune, mais ni identité ni action en attente partagées."""
    svc, _ = make_service(tmp_path)
    a, b = svc.new_session(), svc.new_session()
    for intent, slots in ((I.ANNULER_COMMANDE, SARA), (I.AFFIRMER, {}), (I.AFFIRMER, {})):
        a.policy.handle(proposal(intent, **slots), a.state)
    assert a.store.get_order(1042).status.value == b.store.get_order(1042).status.value == "annulee"
    assert a.state.is_verified and not b.state.is_verified and a.state.session_id != b.state.session_id
    assert len(a.store.audit_entries(a.state.session_id)) == 1 and b.store.audit_entries(b.state.session_id) == []
    a.store.close(), b.store.close()
    again, _ = make_service(tmp_path)                                   # application relancée
    assert again.new_session().store.get_order(1042).status.value == "annulee"
    assert again.new_session(persistent=False).store.get_order(1042).status.value == "en_attente"


def test_no_silent_replacement_of_a_transcription_model(tmp_path):
    svc, loaded = make_service(tmp_path, unavailable={"stt-scratch"})
    with pytest.raises(ModelNotAvailableError):
        svc.get_model("stt", "stt-scratch")
    assert ("stt", "whisper-base") not in loaded


def test_understanding_falls_back_with_a_warning(tmp_path):
    svc, _ = make_service(tmp_path, unavailable={"nlu-scratch"})
    model, warning = svc.get_model("nlu", "nlu-scratch")
    assert "Repli sur qwen2.5-0.5b" in warning and model is svc.get_model("nlu", "qwen2.5-0.5b")[0]


# --------------------------------------------------------------- utilitaires
@pytest.mark.parametrize("text,expected", [
    ("la commande 1000 42", "la commande 1042"),
    ("code postal 20 250", "code postal 20250"),
    ("commande 2000 87 et 75 011", "commande 2087 et 75011"),
    ("1042", "1042"),
    ("rien", "rien"),
])
def test_normalize_spoken_numbers(text, expected):
    assert normalize_spoken_numbers(text) == expected


def test_audio_helpers():
    stereo_int16 = (np.ones((1000, 2)) * 16384).astype(np.int16)
    mono = to_mono_float32(stereo_int16)
    assert mono.shape == (1000,) and mono.dtype == np.float32 and abs(mono[0] - 0.5) < 1e-3
    assert resample(np.zeros(48000, dtype=np.float32), 48000, 16000).shape == (16000,)


def test_tts_text_preparation():
    assert prepare_text("Total : 79,00 €, livraison de 8 h à 12 h") == "Total : 79 euros 00, livraison de 8 heures à 12 heures"
    chunks = split_sentences("Phrase un. " + "mot " * 80 + "fin.")
    assert len(chunks) >= 2 and all(len(c) <= 221 for c in chunks)
