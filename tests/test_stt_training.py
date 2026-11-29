"""Boucle d'entraînement STT : apprentissage, checkpoints, conservation, reprise, budget (données synthétiques)."""

import random

import numpy as np

from voice_secretary.stt.scratch_model import STTConfig
from voice_secretary.training.stt_train import TrainConfig, Trainer, length_batches

TINY = STTConfig(conv_channels=8, hidden=48, layers=1, dropout=0.0)


def tone(freq, seconds=1.0):
    t = np.arange(int(16000 * seconds)) / 16000
    return np.sin(2 * np.pi * freq * t).astype(np.float32)


DATA = [(tone(300), "oui"), (tone(2000), "non")] * 4


def test_length_batches_cover_everything_once():
    d = [1.0, 5.0, 2.0, 2.5, 9.0, 0.5]
    batches = length_batches(d, 6.0, random.Random(0))
    assert sorted(i for b in batches for i in b) == list(range(len(d)))
    assert all(sum(d[i] for i in b) <= 6.0 or len(b) == 1 for b in batches)


def test_training_learns_and_keeps_checkpoints(tmp_path):
    cfg = TrainConfig(lr=5e-3, batch_seconds=4.0, max_epochs=200, save_every_steps=50, eval_every_steps=100, augment=False,
                      keep_last=2)
    losses = []
    tr = Trainer(tmp_path, TINY, cfg, log=lambda m: losses.append(float(m.split()[-1])) if "perte" in m else None)
    result = tr.fit(DATA, DATA[:2])
    # La boucle apprend : la perte chute nettement et au moins un des deux « mots » est reconnu.
    # (Un son pur est un signal artificiel : la vraie vérification M0 se fait sur données réelles.)
    assert losses[-1] < losses[0] * 0.5
    assert result["best_wer"] <= 0.5
    assert len(list(tmp_path.glob("ckpt_*.pt"))) == 2       # 2 derniers seulement
    assert (tmp_path / "best" / "model.pt").exists()
    assert (tmp_path / "journal_entrainement.jsonl").read_text(encoding="utf-8").count("evaluation") >= 1


def test_resume_restores_state(tmp_path):
    cfg = TrainConfig(lr=3e-3, batch_seconds=4.0, max_epochs=3, save_every_steps=5, eval_every_steps=1000, augment=False)
    first = Trainer(tmp_path, TINY, cfg, log=lambda m: None)
    first.fit(DATA, [])
    step, compute = first.step, first.compute_seconds
    again = Trainer(tmp_path, TINY, TrainConfig(**{**cfg.__dict__, "max_epochs": 5}), log=lambda m: None)
    assert again.resume()
    assert again.step == step and again.compute_seconds == compute and again.epoch == 3
    again.fit(DATA, [])
    assert again.step > step


def test_lazy_dataset_decodes_on_access(tmp_path):
    import io

    import soundfile as sf

    from voice_secretary.training.stt_train import LazyAudioDataset

    buf = io.BytesIO()
    t = np.arange(4000) / 8000                              # 0,5 s à 8 kHz → rééchantillonné à 16 kHz
    sf.write(buf, np.sin(2 * np.pi * 300 * t).astype(np.float32), 8000, format="FLAC")
    ds = LazyAudioDataset([(buf.getvalue(), "oui")], [0.5])
    audio, text = ds[0]
    assert text == "oui" and abs(len(audio) - 8000) <= 2 and audio.dtype == np.float32
    tr = Trainer(tmp_path, TINY, TrainConfig(batch_seconds=4.0, max_epochs=1, eval_every_steps=10_000),
                 log=lambda m: None)
    assert tr.fit(ds, [], durations=ds.durations)["step"] == 1


def test_compute_budget_stops_training(tmp_path):
    cfg = TrainConfig(batch_seconds=4.0, max_epochs=1000, eval_every_steps=10_000)
    tr = Trainer(tmp_path, TINY, cfg, log=lambda m: None)
    result = tr.fit(DATA, [], hours_budget=1e-6)
    assert result["step"] <= 2
