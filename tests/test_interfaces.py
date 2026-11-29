import numpy as np
import pytest

from voice_secretary.dialogue.state import DialogueState
from voice_secretary.nlu.base import Intent, NLUModel, NLUResult, SlotType
from voice_secretary.stt.base import STTModel, STTResult
from voice_secretary.tts.base import TTSModel


class EchoSTT(STTModel):
    name = "echo-stt"

    def transcribe(self, audio, sr):
        signal = self.validate_audio(audio, sr)
        return STTResult(text="bonjour", audio_duration_s=signal.size / sr, model_name=self.name)


class KeywordNLU(NLUModel):
    name = "keyword-nlu"

    def understand(self, text, state):
        intent = Intent.ANNULER_COMMANDE if "annuler" in text else Intent.HORS_SUJET
        return NLUResult(intent=intent, model_name=self.name)


class SilenceTTS(TTSModel):
    name = "silence-tts"

    def synthesize(self, text):
        self.validate_text(text)
        return np.zeros(1600, dtype=np.float32), 16000


@pytest.mark.parametrize("base", [STTModel, NLUModel, TTSModel])
def test_abstract_bases_cannot_be_instantiated(base):
    with pytest.raises(TypeError):
        base()


def test_stt_contract_and_stereo_downmix():
    stt = EchoSTT()
    result = stt.transcribe(np.zeros((8000, 2)), 16000)
    assert result.audio_duration_s == pytest.approx(0.5)
    assert result.model_name == "echo-stt"


@pytest.mark.parametrize("audio,sr", [(np.zeros(0), 16000), (np.zeros(10), 0), (np.zeros((2, 2, 2)), 16000)])
def test_stt_rejects_invalid_audio(audio, sr):
    with pytest.raises(ValueError):
        STTModel.validate_audio(audio, sr)


def test_model_name_override():
    assert EchoSTT(model_name="whisper-base").name == "whisper-base"
    assert EchoSTT().name == "echo-stt"


def test_nlu_contract():
    result = KeywordNLU().understand("je veux annuler", DialogueState())
    assert result.intent is Intent.ANNULER_COMMANDE
    assert result.slots == {}


def test_closed_intent_and_slot_lists():
    assert {i.value for i in Intent} == {
        "salutation", "fournir_identite", "statut_commande", "confirmer_commande",
        "annuler_commande", "modifier_commande", "question_faq", "affirmer", "nier",
        "au_revoir", "hors_sujet",
    }
    assert SlotType("numero_commande") is SlotType.NUMERO_COMMANDE
    with pytest.raises(ValueError):
        Intent("supprimer_base")


def test_tts_contract():
    audio, sr = SilenceTTS().synthesize("Bonjour")
    assert audio.dtype == np.float32 and sr == 16000
    with pytest.raises(ValueError):
        SilenceTTS().synthesize("   ")


def test_dialogue_state_defaults():
    state = DialogueState()
    assert not state.is_verified
    state.add_turn("client", "Bonjour")
    state.add_turn("assistant", "Bonjour, que puis-je faire pour vous ?")
    state.add_turn("client", "Annuler ma commande")
    assert state.turn_index == 2
    assert DialogueState().session_id != state.session_id
