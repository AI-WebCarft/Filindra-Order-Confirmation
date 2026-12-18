"""Pipeline vocal et service de l'interface, avec des modèles simulés (aucun téléchargement)."""

import numpy as np
import pytest

from tests.conftest import SARA, nlu as proposal
from voice_secretary.audio import resample, to_mono_float32
from voice_secretary.dialogue.policy import DecisionKind as K
from voice_secretary.nlu.base import Intent as I, NLUModel
from voice_secretary.pipeline import InputTooLongError
from voice_secretary.registry import ModelNotAvailableError
from voice_secretary.service import Selection, VoiceSecretaryService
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

    cfg = dataclasses.replace(load_config(), logs_dir=tmp_path)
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


SEL = Selection(stt="whisper-base", nlu="qwen2.5-0.5b", tts="mms-tts-fra")


def test_voice_scenario_end_to_end(tmp_path):
    svc, loaded = make_service(tmp_path, ["je veux annuler", "commande 1000 42 Sara Benali 20 250", "oui"])
    s = svc.new_session()
    start = svc.start(s, SEL)
    assert start["audio"] is not None and start["history"][0]["role"] == "assistant"
    audio = np.zeros(16000, dtype=np.float32)
    v1 = svc.handle_audio(s, audio, 16000, SEL)
    assert v1["decision"]["type"] == "demander_identite"
    v2 = svc.handle_audio(s, audio, 16000, SEL)
    assert v2["transcript"] == "commande 1000 42 Sara Benali 20 250"     # transcription brute affichée
    assert v2["decision"]["type"] == "confirmation_demandee"
    assert v2["security"]["action_en_attente"]["action"] == "annuler"
    assert v2["order"]["order_id"] == 1042
    v3 = svc.handle_audio(s, audio, 16000, SEL)
    assert v3["executed"] and v3["order"]["status"] == "annulee"
    assert len(v3["audit"]) == 1
    assert {"stt_s", "nlu_s", "tts_s"} <= set(v3["timings"])
    assert len(v3["history"]) == 7
    # un seul modèle lourd à la fois : les modèles sont rechargés à la demande au lieu d'être tous gardés
    assert set(loaded) == {("nlu", "qwen2.5-0.5b"), ("stt", "whisper-base"), ("tts", "mms-tts-fra")}
    assert len(svc.loaded()) == 1


def test_sessions_are_isolated(tmp_path):
    svc, _ = make_service(tmp_path)
    a, b = svc.new_session(), svc.new_session()
    for text in ("je veux annuler", "1042", "oui"):
        svc.handle_text(a, text, SEL)
    assert a.store.get_order(1042).status.value == "annulee"
    assert b.store.get_order(1042).status.value == "en_attente"
    assert a.state.session_id != b.state.session_id


def test_scratch_model_falls_back_to_pretrained(tmp_path):
    svc, loaded = make_service(tmp_path, unavailable={"nlu-scratch"})
    s = svc.new_session()
    view = svc.handle_text(s, "bonjour", Selection("whisper-base", "nlu-scratch", "mms-tts-fra"))
    assert any("Repli sur qwen2.5-0.5b" in w for w in view["warnings"])
    assert view["proposal"]["intention"] == "hors_sujet"           # la conversation continue
    assert svc.get_model("nlu", "nlu-scratch")[0] is svc.get_model("nlu", "qwen2.5-0.5b")[0]


def test_tts_failure_keeps_text_reply(tmp_path):
    svc, _ = make_service(tmp_path, tts_fail=True)
    s = svc.new_session()
    view = svc.handle_text(s, "bonjour", SEL)
    assert view["audio"] is None and view["history"][-1]["content"]
    assert any("Synthèse vocale indisponible" in w for w in view["warnings"])


def test_input_too_long(tmp_path):
    svc, _ = make_service(tmp_path, ["x"])
    s = svc.new_session()
    with pytest.raises(InputTooLongError):
        svc.handle_audio(s, np.zeros(16000 * 31, dtype=np.float32), 16000, SEL)


def test_generative_mode_with_non_generative_model_warns(tmp_path):
    svc, _ = make_service(tmp_path)
    view = svc.handle_text(svc.new_session(), "bonjour", Selection("whisper-base", "qwen2.5-0.5b",
                                                                   "mms-tts-fra", "generative"))
    assert any("gabarits" in w for w in view["warnings"])


@pytest.mark.parametrize("trained", [False, True])
def test_model_choices_show_availability(tmp_path, monkeypatch, trained):
    """L'étiquette suit la présence réelle du modèle entraîné (indépendant du contenu de models/ sur ce PC)."""
    from voice_secretary.stt.scratch_stt import ScratchSTT
    monkeypatch.setattr(ScratchSTT, "is_ready", staticmethod(lambda *a, **k: trained))
    svc, _ = make_service(tmp_path)
    labels = dict((name, label) for label, name in svc.model_choices("stt"))
    assert ("non disponible" in labels["stt-scratch"]) is not trained
    assert "non disponible" not in labels["whisper-base"]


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
