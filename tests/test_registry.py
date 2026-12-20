import pytest

from voice_secretary import registry
from voice_secretary.registry import ModelNotAvailableError, ModelSpec


def test_all_planned_models_declared():
    names = {(s.kind, s.name) for s in registry.list_models()}
    assert names == {
        ("stt", "whisper-base"), ("stt", "stt-scratch"),
        ("nlu", "qwen2.5-0.5b"), ("nlu", "nlu-scratch"),
        ("tts", "mms-tts-fra"), ("tts", "pocket-tts-estelle"), ("tts", "tts-scratch"),
    }


def test_each_kind_has_pretrained_and_scratch():
    for kind in ("stt", "nlu", "tts"):
        families = {s.family for s in registry.list_models(kind)}
        assert families == {"pretrained", "scratch"}


def test_default_config_models_are_declared():
    from voice_secretary.config import load_config

    cfg = load_config()
    for kind, name in (("stt", cfg.stt_model), ("nlu", cfg.nlu_model), ("tts", cfg.tts_model)):
        registry.get_spec(kind, name)


def test_unknown_model():
    with pytest.raises(ModelNotAvailableError, match="inconnu"):
        registry.get_spec("stt", "inexistant")


def test_planned_but_not_implemented_model():
    # Le TTS scratch n'est implémenté qu'à l'étape 8.
    assert not registry.is_available("tts", "tts-scratch")
    with pytest.raises(ModelNotAvailableError, match="étape 8"):
        registry.create("tts", "tts-scratch")


def test_pretrained_models_implemented():
    for kind, name in (("stt", "whisper-base"), ("nlu", "qwen2.5-0.5b"), ("tts", "mms-tts-fra"), ("tts", "pocket-tts-estelle")):
        assert registry.is_available(kind, name)


@pytest.fixture(autouse=True)
def _registry_restored(monkeypatch):
    """Un modèle déclaré par un test ne doit pas rester pour les tests suivants."""
    monkeypatch.setattr(registry, "_SPECS", dict(registry._SPECS))


def test_register_and_create_custom_model():
    registry.register(ModelSpec(
        name="echo-test", kind="stt", target="tests.test_interfaces:EchoSTT",
        family="pretrained", step=0, description="modèle de test",
    ))
    model = registry.create("stt", "echo-test")
    assert model.name == "echo-test"
    assert registry.is_available("stt", "echo-test")


def test_rejects_class_of_wrong_kind():
    registry.register(ModelSpec(
        name="wrong-kind", kind="tts", target="tests.test_interfaces:EchoSTT",
        family="scratch", step=0, description="STT déclaré comme TTS",
    ))
    with pytest.raises(TypeError):
        registry.create("tts", "wrong-kind")
