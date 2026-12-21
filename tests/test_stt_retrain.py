"""Réentraînement du STT scratch (21/12/2026) : départ depuis le modèle exporté, variations, journal, sélection.

Petits entraînements sur CPU (RUN_CPU_TRAIN=1), comme tests/test_stt_training.py.
"""

import json
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from voice_secretary.stt.scratch_model import ALPHABET, STTConfig
from voice_secretary.training.stt_train import (
    TrainConfig, Trainer, check_resume, data_fingerprint, export_best, file_sha256,
)

TINY = STTConfig(conv_channels=8, hidden=48, layers=1, dropout=0.0)
CFG = TrainConfig(lr=3e-3, batch_seconds=2.0, max_epochs=3, save_every_steps=3, eval_every_steps=4)
QUIET = dict(log=lambda m: None)


def tone(freq, seconds=1.0):
    t = np.arange(int(16000 * seconds)) / 16000
    return (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


DATA = [(tone(300), "oui"), (tone(2000), "non")] * 4


def journal(path):
    return [json.loads(line) for line in (path / "journal_entrainement.jsonl").read_text(encoding="utf-8").splitlines()]


def exported(tmp_path, cfg=TINY):
    """Un « modèle de l'application » : entraîné un peu puis exporté comme dans le notebook 04."""
    t = Trainer(tmp_path / "v1", cfg, replace(CFG, max_epochs=1), **QUIET)
    t.fit(DATA, DATA)
    export_best(tmp_path / "v1", tmp_path / "model_v1")
    return tmp_path / "model_v1" / "model.pt"


# ------------------------------------------------------------------ empreinte : les anciens checkpoints restent relisibles
def test_new_fields_at_default_keep_the_old_fingerprint(tmp_path):
    legacy = {k: v for k, v in asdict(CFG).items()
              if k not in ("wave_augment", "init_sha256", "select_on", "log_loss_every")}
    t = Trainer(tmp_path, TINY, CFG, data_id="d", **QUIET)
    assert t.fingerprint == data_fingerprint(asdict(TINY), legacy, ALPHABET, "d")
    for k, change in enumerate((dict(wave_augment=True), dict(init_sha256="ab"), dict(select_on=("val",)))):
        assert Trainer(tmp_path / str(k), TINY, replace(CFG, **change), data_id="d", **QUIET).fingerprint \
            != t.fingerprint


# ------------------------------------------------------------------ départ depuis le modèle exporté
def test_start_from_loads_the_verified_weights(tmp_path):
    model = exported(tmp_path)
    cfg = replace(CFG, init_sha256=file_sha256(model))
    t = Trainer(tmp_path / "v2", TINY, cfg, **QUIET)
    t.start_from(model)
    want = torch.load(model, weights_only=True)
    assert all(torch.equal(t.model.state_dict()[k], v) for k, v in want.items())
    assert journal(tmp_path / "v2")[0]["event"] == "depart"


def test_start_from_refuses_another_file(tmp_path):
    model = exported(tmp_path)
    t = Trainer(tmp_path / "v2", TINY, replace(CFG, init_sha256="0" * 64), **QUIET)
    with pytest.raises(ValueError, match="SHA-256"):
        t.start_from(model)
    with pytest.raises(ValueError, match="init_sha256"):
        Trainer(tmp_path / "v3", TINY, CFG, **QUIET).start_from(model)


def test_start_from_refuses_another_architecture(tmp_path):
    model = exported(tmp_path)
    other = STTConfig(conv_channels=8, hidden=32, layers=1, dropout=0.0)
    t = Trainer(tmp_path / "v2", other, replace(CFG, init_sha256=file_sha256(model)), **QUIET)
    with pytest.raises(ValueError, match="architecture"):
        t.start_from(model)


def test_start_from_only_at_the_very_beginning(tmp_path):
    model = exported(tmp_path)
    cfg = replace(CFG, init_sha256=file_sha256(model))
    t = Trainer(tmp_path / "v2", TINY, cfg, **QUIET)
    t.start_from(model)
    t.fit(DATA, DATA)
    again = Trainer(tmp_path / "v2", TINY, cfg, **QUIET)
    with pytest.raises(RuntimeError, match="début"):
        again.start_from(model)
    assert again.resume()                           # la suite normale : reprise, jamais un nouveau départ


def test_starting_from_the_model_beats_starting_from_scratch(tmp_path):
    model = exported(tmp_path)
    cfg = replace(CFG, max_epochs=1, init_sha256=file_sha256(model))
    warm = Trainer(tmp_path / "chaud", TINY, cfg, **QUIET)
    warm.start_from(model)
    cold = Trainer(tmp_path / "froid", TINY, replace(cfg, init_sha256=""), **QUIET)
    assert warm.evaluate({"v": DATA})["wer"] <= cold.evaluate({"v": DATA})["wer"]


# ------------------------------------------------------------------ variations d'enregistrement pendant l'entraînement
def test_variations_depend_only_on_step_and_rank(tmp_path):
    t = Trainer(tmp_path, TINY, replace(CFG, wave_augment=True), **QUIET)
    a = t.vary(DATA[:2])
    b = t.vary(DATA[:2])
    t.step += 1
    c = t.vary(DATA[:2])
    assert all(np.array_equal(x, y) for (x, _), (y, _) in zip(a, b))
    assert not np.array_equal(a[0][0], c[0][0])
    assert [s for _, s in a] == ["oui", "non"]
    assert Trainer(tmp_path / "off", TINY, CFG, **QUIET).vary(DATA[:2]) is not None
    assert all(x is y for (x, _), (y, _) in zip(Trainer(tmp_path / "o", TINY, CFG, **QUIET).vary(DATA[:2]), DATA[:2]))


def test_resume_stays_exact_with_variations(tmp_path):
    durations = [len(a) / 16000 for a, _ in DATA]
    pairs = check_resume(DATA, durations, TINY, replace(CFG, wave_augment=True), "cpu", tmp_path, tol=1e-4)
    assert len(pairs) == 3


def test_validation_never_sees_variations(tmp_path, monkeypatch):
    t = Trainer(tmp_path, TINY, replace(CFG, wave_augment=True), **QUIET)
    monkeypatch.setattr(t, "vary", lambda ex: pytest.fail("variation appliquée en validation"))
    t.evaluate({"v": DATA})


# ------------------------------------------------------------------ journal : perte et WER d'entraînement
def test_journal_records_loss_and_training_wer(tmp_path):
    t = Trainer(tmp_path, TINY, replace(CFG, log_loss_every=2), **QUIET)
    t.fit(DATA, {"val": DATA[:2]}, probe=DATA[:4])
    j = journal(tmp_path)
    losses = [e for e in j if e["event"] == "perte"]
    evals = [e for e in j if e["event"] == "evaluation"]
    assert losses and all(np.isfinite(e["perte"]) and e["lr"] > 0 for e in losses)
    assert [e["step"] for e in losses] == list(range(2, 2 * len(losses) + 1, 2))
    assert evals and all("wer" in e["entrainement"] and "cer" in e["entrainement"] for e in evals)


def test_probe_never_decides_the_best_model(tmp_path, monkeypatch):
    t = Trainer(tmp_path, TINY, CFG, **QUIET)
    t.probe = DATA[:2]
    wer = {"val": 0.5, "entrainement": 0.0}
    monkeypatch.setattr(t, "evaluate", lambda sets: {"wer": 0.5, "cer": 0.5, "jeux": {
        k: {"wer": wer[k], "cer": wer[k], "exemples": []} for k in sets}})
    t._eval_and_keep_best({"val": DATA})
    assert t.best_wer == 0.5


# ------------------------------------------------------------------ jeux qui décident du meilleur modèle
def fake(t, monkeypatch, per):
    monkeypatch.setattr(t, "evaluate", lambda sets: {
        "wer": sum(per.values()) / len(per), "cer": 0.0,
        "jeux": {k: {"wer": v, "cer": v / 2, "exemples": []} for k, v in per.items()}})


def test_best_is_chosen_on_the_selected_sets(tmp_path, monkeypatch):
    t = Trainer(tmp_path, TINY, replace(CFG, select_on=("cv_dev", "domaine")), **QUIET)
    fake(t, monkeypatch, {"mls_dev": 0.1, "cv_dev": 0.6, "domaine": 0.4})
    t._eval_and_keep_best({})
    info = json.loads((tmp_path / "best.pt.json").read_text(encoding="utf-8"))
    assert t.best_wer == pytest.approx(0.5) and info["val_wer"] == pytest.approx(0.5)
    assert info["select_on"] == ["cv_dev", "domaine"] and info["val_jeux"]["mls_dev"] == 0.1


def test_missing_selected_set_is_refused(tmp_path, monkeypatch):
    t = Trainer(tmp_path, TINY, replace(CFG, select_on=("domaine",)), **QUIET)
    fake(t, monkeypatch, {"mls_dev": 0.1})
    with pytest.raises(ValueError, match="domaine"):
        t._eval_and_keep_best({})


def test_loss_still_goes_down_with_variations(tmp_path):
    """Les tonalités de test ne ressemblent pas à de la parole (le filtre passe-bande peut les effacer) : on vérifie
    seulement que l'apprentissage progresse malgré les variations."""
    t = Trainer(tmp_path, TINY, replace(CFG, max_epochs=40, eval_every_steps=10**9, save_every_steps=10**9,
                                         wave_augment=True, log_loss_every=10), **QUIET)
    t.fit(DATA, {})
    losses = [e["perte"] for e in journal(tmp_path) if e["event"] == "perte"]
    assert len(losses) >= 4 and losses[-1] < 0.8 * losses[0]


# ------------------------------------------------------------------ audit du 21/12 (R1) : lots préparés en avance
def test_batch_plan_follows_the_original_order():
    from voice_secretary.training.stt_train import batch_plan, epoch_batches

    durations = [len(a) / 16000 for a, _ in DATA]
    expected, step, epoch, pos = [], 0, 0, 0
    batches = epoch_batches(durations, CFG, 0)
    while step < 9:
        if pos >= len(batches):
            epoch, pos = epoch + 1, 0
            batches = epoch_batches(durations, CFG, epoch)
        expected.append((step, epoch, pos, batches[pos]))
        step, pos = step + 1, pos + 1
    assert list(batch_plan(durations, CFG, 0, 0, 0, 9)) == expected
    assert list(batch_plan(durations, CFG, 4, *expected[4][1:3], 9)) == expected[4:]


@pytest.mark.parametrize("workers", [1, 3])
def test_workers_give_exactly_the_same_training(tmp_path, workers):
    cfg = replace(CFG, wave_augment=True, max_epochs=2)
    seq = Trainer(tmp_path / "seq", TINY, cfg, **QUIET)       # l'un après l'autre : la graine est globale
    seq.fit(DATA, {"val": DATA[:2]})
    par = Trainer(tmp_path / "par", TINY, cfg, workers=workers, **QUIET)
    par.fit(DATA, {"val": DATA[:2]})
    assert seq.step == par.step > 0
    for k, v in seq.model.state_dict().items():
        assert torch.equal(v, par.model.state_dict()[k]), k
    evals = [[{k: v for k, v in e.items() if k != "time"} for e in journal(tmp_path / d) if e["event"] == "evaluation"]
             for d in ("seq", "par")]
    assert evals[0] == evals[1] and evals[0]


def test_workers_resume_after_interruption_like_sequential(tmp_path, monkeypatch):
    cfg = replace(CFG, wave_augment=True, max_epochs=2)
    ref = Trainer(tmp_path / "ref", TINY, cfg, **QUIET)
    ref.fit(DATA, {"val": DATA[:2]})
    cut = Trainer(tmp_path / "cut", TINY, cfg, workers=2, **QUIET)
    real = cut.train_step

    def crash(*a, **k):                     # coupure de session au pas 5 (dernier checkpoint : pas 3)
        if cut.step == 5:
            raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(cut, "train_step", crash)
    with pytest.raises(KeyboardInterrupt):
        cut.fit(DATA, {"val": DATA[:2]})
    again = Trainer(tmp_path / "cut", TINY, cfg, workers=2, **QUIET)
    assert again.resume() and again.step == 3
    again.fit(DATA, {"val": DATA[:2]})
    assert again.step == ref.step
    for k, v in ref.model.state_dict().items():
        assert torch.allclose(v, again.model.state_dict()[k], atol=1e-5), k


def test_measure_speed_with_workers(tmp_path):
    from voice_secretary.training.stt_train import measure_speed

    durations = [len(a) / 16000 for a, _ in DATA]
    step_s, eval_s = measure_speed(DATA, durations, {"v": DATA[:2]}, TINY, replace(CFG, wave_augment=True), "cpu",
                                   tmp_path, steps=6, warm=2, workers=2)
    assert step_s > 0 and eval_s > 0
