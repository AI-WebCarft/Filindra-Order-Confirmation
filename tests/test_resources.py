"""Adaptation au PC de démonstration : RAM contrôlée, un modèle lourd à la fois, audio vérifié avant décodage."""

import dataclasses
import gc
import io
import weakref

import numpy as np
import pytest
import soundfile as sf

from voice_secretary import resources
from voice_secretary.config import load_config
from voice_secretary.resources import AudioLimits, AudioRejected, InsufficientMemory, read_audio_file
from voice_secretary.service import Selection, VoiceSecretaryService
from voice_secretary.stt.base import STTModel, STTResult
from voice_secretary.tts.base import TTSModel
from voice_secretary.nlu.base import Intent, NLUModel, NLUResult


CLOSED, NAMES = [], []


class Heavy:
    """Modèle factice qui porte un gros tableau : sa libération est observable."""

    def __init__(self, kind, name):
        self.name, self.kind = name, kind
        self.weights = np.ones(1_000_000)

    def transcribe(self, audio, sr):
        return STTResult("bonjour", audio.size / sr, self.name)

    def understand(self, text, state):
        return NLUResult(Intent.HORS_SUJET, {}, self.name, 1.0)

    def synthesize(self, text):
        return np.zeros(800, dtype=np.float32), 16000

    def close(self):
        CLOSED.append(id(self))


def make(tmp_path, free=100.0, **res):
    base = load_config()
    config = dataclasses.replace(base, logs_dir=tmp_path,
                                 raw={**base.raw, "resources": {**base.raw.get("resources", {}), **res}})
    made, peak = [], []

    def factory(kind, name):
        peak.append(sum(1 for k in svc.loaded() if svc._is_heavy(k)))
        NAMES.append(name)
        m = Heavy(kind, name)
        made.append(m)
        return m
    svc = VoiceSecretaryService(config, factory, available_gb=lambda: free)
    return svc, made, peak


SEL = Selection(stt="whisper-base", nlu="qwen2.5-0.5b", tts="mms-tts-fra")


def test_never_two_heavy_models_and_really_released(tmp_path):
    svc, made, peak = make(tmp_path)
    s = svc.new_session()
    for _ in range(3):
        svc.handle_audio(s, np.zeros(16000, dtype=np.float32), 16000, SEL)
    assert max(peak) == 0                                   # au moment de charger, aucun autre lourd présent
    assert len(svc.loaded()) == 1
    released = [m for m in made if id(m) in CLOSED]
    assert released and all(not vars(m) for m in released)  # poids détachés, même si l'objet survivait
    refs = [weakref.ref(m) for m in made]
    del released
    made.clear()
    svc.release_all()
    gc.collect()
    assert all(r() is None for r in refs) and svc.loaded() == []


def test_light_model_stays_loaded(tmp_path):
    svc, made, _ = make(tmp_path)
    NAMES.clear()
    s = svc.new_session()
    sel = Selection("whisper-base", "nlu-scratch", "mms-tts-fra")
    svc.handle_audio(s, np.zeros(16000, dtype=np.float32), 16000, sel)
    svc.handle_audio(s, np.zeros(16000, dtype=np.float32), 16000, sel)
    assert NAMES.count("nlu-scratch") == 1 and NAMES.count("whisper-base") == 2   # NLU scratch gardé
    assert ("nlu", "nlu-scratch") in svc.loaded()


def test_insufficient_memory_is_refused_before_loading(tmp_path):
    svc, made, _ = make(tmp_path, free=1.0)                     # 1 Go libre, marge 0,8 Go
    with pytest.raises(InsufficientMemory, match="RAM libre insuffisante"):
        svc.get_model("nlu", "qwen2.5-0.5b")
    assert made == [] and svc.loaded() == []
    assert svc.get_model("nlu", "nlu-scratch")[0].name == "nlu-scratch"   # le modèle léger passe


def test_comparison_unloads_qwen(tmp_path):
    svc, made, _ = make(tmp_path)
    rows = svc.compare_nlu("je veux annuler", ["nlu-scratch", "qwen2.5-0.5b"])
    assert len(rows) == 2 and ("nlu", "qwen2.5-0.5b") not in svc.loaded()
    svc2, made2, _ = make(tmp_path, free=1.0)
    rows = svc2.compare_nlu("je veux annuler", ["nlu-scratch", "qwen2.5-0.5b"])
    assert "RAM libre insuffisante" in rows[1]["erreur"] and rows[0].get("erreur") is None


def test_heavy_limit_is_configurable(tmp_path):
    svc, _, peak = make(tmp_path, max_heavy_models=2)
    svc.get_model("stt", "whisper-base")
    svc.get_model("tts", "mms-tts-fra")
    assert len(svc.loaded()) == 2


def test_settings_read_from_config():
    s = resources.Settings.from_config(load_config())
    assert (s.torch_threads, s.ram_margin_gb, s.max_heavy_models, s.max_upload_mb) == (2, 0.8, 1, 15.0)
    assert resources.Settings.from_config(object()) == resources.Settings()


def test_threads_limited_once(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(resources, "limit_threads", calls.append)
    svc, _, _ = make(tmp_path)
    svc.get_model("stt", "whisper-base")
    svc.get_model("tts", "mms-tts-fra")
    assert calls == [2]


def test_limit_threads_really_sets_torch():
    import torch
    resources.limit_threads(2)
    assert torch.get_num_threads() == 2


# ------------------------------------------------------------------ audio vérifié avant décodage
def wav(path, seconds, sr=16000, ch=1, fmt="WAV"):
    sf.write(path, np.zeros((int(seconds * sr), ch), dtype=np.float32), sr, format=fmt)
    return path


def test_valid_audio_is_read(tmp_path):
    for fmt, ext in (("WAV", "wav"), ("FLAC", "flac"), ("OGG", "ogg")):
        data, sr = read_audio_file(wav(tmp_path / f"a.{ext}", 2.0, fmt=fmt))
        assert sr == 16000 and abs(len(data) - 32000) < 400


@pytest.mark.parametrize("make_file,msg", [
    (lambda p: wav(p / "long.wav", 31), "maximum 30 s"),
    (lambda p: wav(p / "c.wav", 1, ch=6), "canaux"),
    (lambda p: wav(p / "r.wav", 1, sr=4000), "Hz"),
    (lambda p: (p / "x.wav").write_bytes(b"pas un fichier audio") and p / "x.wav", "non pris en charge"),
    (lambda p: (p / "v.webm").write_bytes(b"\x1aE\xdf\xa3" + b"0" * 100) and p / "v.webm", "non pris en charge"),
])
def test_bad_audio_refused(tmp_path, make_file, msg):
    with pytest.raises(AudioRejected, match=msg):
        read_audio_file(make_file(tmp_path))


def test_size_checked_before_reading_header(tmp_path, monkeypatch):
    p = wav(tmp_path / "a.wav", 2.0)
    called = []
    monkeypatch.setattr(sf, "info", lambda *a, **k: called.append(1))
    with pytest.raises(AudioRejected, match="Mo"):
        read_audio_file(p, AudioLimits(max_bytes=1000))
    assert not called


def test_long_audio_never_decoded(tmp_path, monkeypatch):
    """Un fichier trop long est refusé sur son en-tête : sf.read n'est jamais appelé."""
    p = wav(tmp_path / "long.wav", 40)
    monkeypatch.setattr(sf, "read", lambda *a, **k: pytest.fail("décodage d'un fichier refusé"))
    with pytest.raises(AudioRejected):
        read_audio_file(p)


def test_service_reads_audio_file_with_its_limits(tmp_path):
    svc, _, _ = make(tmp_path)
    s = svc.new_session()
    v = svc.handle_audio_file(s, wav(tmp_path / "a.wav", 1.0), SEL)
    assert v["transcript"] == "bonjour"
    with pytest.raises(AudioRejected):
        svc.handle_audio_file(s, wav(tmp_path / "b.wav", 31.0), SEL)


def test_refusals_are_logged_and_state_unchanged(tmp_path):
    """Un refus faute de RAM (STT ou NLU) apparaît dans le journal et n'ajoute pas de tour fantôme."""
    import json
    svc, _, _ = make(tmp_path, free=1.0)                        # STT lourd refusé, NLU scratch accepté
    s = svc.new_session()
    with pytest.raises(InsufficientMemory):
        svc.handle_audio(s, np.zeros(16000, dtype=np.float32), 16000, SEL)
    with pytest.raises(InsufficientMemory):
        svc.handle_text(s, "bonjour", Selection("whisper-base", "qwen2.5-0.5b", "mms-tts-fra"))
    assert s.state.turn_index == 0
    events = [json.loads(l) for l in s.logger.path.read_text(encoding="utf-8").splitlines()]
    errors = [(e["data"]["stage"], "RAM libre insuffisante" in e["data"]["message"]) for e in events if e["event"] == "error"]
    assert errors == [("stt", True), ("nlu", True)]
