"""Boucle d'entraînement STT : reprise exacte, checkpoints, budget, valeurs non finies (données synthétiques, CPU)."""

import io
import json
import random
from dataclasses import replace

import numpy as np
import pytest
import torch

from voice_secretary.stt.scratch_model import (
    CTCModel, STTConfig, load_checkpoint, save_checkpoint, spec_augment, valid_mask,
)
from voice_secretary.training import stt_train as T
from voice_secretary.training.stt_train import (
    GPUClock, LazyAudioDataset, NonFinite, TrainConfig, Trainer, epoch_batches, export_best, learning_rate,
    length_batches, plan_steps, verified_info,
)

TINY = STTConfig(conv_channels=8, hidden=48, layers=1, dropout=0.0)
DROP = STTConfig(conv_channels=4, hidden=16, layers=2, dropout=0.3)
CFG = TrainConfig(lr=3e-3, batch_seconds=2.0, max_epochs=3, save_every_steps=3, eval_every_steps=4)
QUIET = dict(log=lambda m: None)


def tone(freq, seconds=1.0):
    t = np.arange(int(16000 * seconds)) / 16000
    return np.sin(2 * np.pi * freq * t).astype(np.float32)


DATA = [(tone(300), "oui"), (tone(2000), "non")] * 4
MIX = [(tone(200 + 150 * i, 0.4 + 0.07 * i), "oui" if i % 2 else "non") for i in range(11)]


class Cut(Exception):
    pass


# ------------------------------------------------------------------ lots et taux d'apprentissage
def test_length_batches_cover_everything_and_count_padding():
    rng = random.Random(1)
    d = [rng.uniform(1, 20) for _ in range(300)]
    b = length_batches(d, 160, random.Random(0))
    assert sorted(i for x in b for i in x) == list(range(300))
    assert all(max(d[i] for i in x) * len(x) <= 160 for x in b)
    padded = sum(max(d[i] for i in x) * len(x) for x in b)
    assert padded < 1.2 * sum(d)                                              # peu de remplissage
    assert length_batches([500.0], 160, random.Random(0)) == [[0]]


def test_batches_vary_between_epochs_but_are_reproducible():
    d = [random.Random(i).uniform(1, 20) for i in range(200)]
    cfg = TrainConfig()
    e0, e1 = epoch_batches(d, cfg, 0), epoch_batches(d, cfg, 1)
    assert {frozenset(b) for b in e0} != {frozenset(b) for b in e1}
    assert e0 == epoch_batches(d, cfg, 0) and e0 != epoch_batches(d, replace(cfg, seed=7), 0)


def test_learning_rate_shape():
    lr = [learning_rate(s, 1000, 1e-3) for s in range(1000)]
    assert lr[0] < 2e-5 and max(lr) <= 1e-3 and lr.index(max(lr)) in (79, 80)
    assert lr[79:] == sorted(lr[79:], reverse=True) and 0 < lr[-1] < 1e-6
    assert all(learning_rate(s, 1, 1e-3) > 0 for s in range(2))


# ------------------------------------------------------------------ apprentissage
def test_training_learns_and_keeps_checkpoints(tmp_path):
    cfg = TrainConfig(lr=5e-3, batch_seconds=4.0, max_epochs=200, save_every_steps=50, eval_every_steps=100, augment=False)
    losses = []
    tr = Trainer(tmp_path, TINY, cfg, log=lambda m: losses.append(float(m.split()[3])) if " perte " in m else None)
    result = tr.fit(DATA, DATA[:2])
    assert losses[-1] < losses[0] * 0.5 and result["best_wer"] <= 0.5 and result["raison"] == "termine"
    assert len(list(tmp_path.glob("ckpt_*.pt"))) == len(list(tmp_path.glob("ckpt_*.pt.json"))) == 2
    assert not list(tmp_path.glob("*.tmp"))
    info = export_best(tmp_path, tmp_path / "m")
    model, meta = load_checkpoint(tmp_path / "m")
    assert meta["val_wer"] == result["best_wer"] == info["val_wer"] and not model.training


def test_mean_of_sets_not_pooled(tmp_path, monkeypatch):
    t = Trainer(tmp_path, TINY, CFG, **QUIET)
    monkeypatch.setattr(T, "greedy_decode", lambda lp, n: ["oui"] * len(n))
    r = t.evaluate({"a": [(tone(500), "oui")] * 20, "b": [(tone(500), "oui je confirme")]})
    assert r["jeux"]["a"]["wer"] == 0 and r["jeux"]["b"]["wer"] == pytest.approx(2 / 3)
    assert r["wer"] == pytest.approx(1 / 3) and t.model.training


# ------------------------------------------------------------------ reprise
def params(t):
    return torch.cat([p.flatten().float() for p in t.model.state_dict().values()])


@pytest.mark.parametrize("cut_at", [1, 4, 5, 7, 10, 13])
def test_resume_is_exact(tmp_path, cut_at, monkeypatch):
    """Coupure n'importe où, dropout et SpecAugment actifs : poids, lots et taux identiques à l'exécution continue."""
    val = {"a": MIX[:2]}
    full = Trainer(tmp_path / "a", DROP, CFG, **QUIET)
    res = full.fit(MIX, val)
    assert res["step"] > 13
    real, calls = Trainer.train_step, []

    def step(self, ex, lr):
        calls.append((self.step, lr, [id(e[0]) for e in ex]))
        out = real(self, ex, lr)
        if len(calls) == cut_at:
            raise Cut
        return out
    monkeypatch.setattr(Trainer, "train_step", step)
    with pytest.raises(Cut):
        Trainer(tmp_path / "b", DROP, CFG, **QUIET).fit(MIX, val)
    torch.rand(5), np.random.rand(5)
    again = Trainer(tmp_path / "b", DROP, CFG, **QUIET)
    assert again.resume() == (cut_at > 3)
    done = again.step
    calls = calls[:done]
    monkeypatch.setattr(Trainer, "train_step", lambda self, ex, lr: calls.append((self.step, lr, [id(e[0]) for e in ex]))
                        or real(self, ex, lr))
    assert again.fit(MIX, val)["step"] == res["step"]
    assert torch.equal(params(full), params(again)) and full.best_wer == again.best_wer
    total = res["step"]
    assert [c[:2] for c in calls] == [(s, learning_rate(s, total, CFG.lr)) for s in range(total)]
    seen = [i for c in calls for i in c[2]]
    assert all(seen.count(id(a)) == CFG.max_epochs for a, _ in MIX)
    assert verified_info(tmp_path / "a/best.pt")["step"] == verified_info(tmp_path / "b/best.pt")["step"]


def trained(path, **k):
    t = Trainer(path, DROP, replace(CFG, **k), **QUIET)
    t.fit(MIX, MIX[:2])
    return t


@pytest.mark.parametrize("damage", ["truncate", "flip", "no_side", "bad_side"])
def test_damaged_last_checkpoint_falls_back(tmp_path, damage):
    trained(tmp_path)
    prev, last = sorted(tmp_path.glob("ckpt_*.pt"))
    b = last.read_bytes()
    if damage == "truncate":
        last.write_bytes(b[:1000])
    elif damage == "flip":
        last.write_bytes(b[:-500] + bytes([b[-500] ^ 1]) + b[-499:])
    elif damage == "no_side":
        (tmp_path / f"{last.name}.json").unlink()
    else:
        (tmp_path / f"{last.name}.json").write_text("[]", encoding="utf-8")
    logs = []
    t = Trainer(tmp_path, DROP, CFG, log=logs.append)
    assert t.resume() and f"{t.step:07d}" in prev.name and any("abîmé" in m for m in logs)


def test_never_restart_silently(tmp_path):
    trained(tmp_path)
    with pytest.raises(RuntimeError, match="resume"):
        Trainer(tmp_path, DROP, CFG, **QUIET).fit(MIX, [])
    for p in tmp_path.glob("ckpt_*.pt"):
        p.write_bytes(b"x")
    with pytest.raises(ValueError, match="Aucun checkpoint valide"):
        Trainer(tmp_path, DROP, CFG, **QUIET).resume()
    for p in tmp_path.glob("ckpt_*"):
        p.unlink()
    with pytest.raises(ValueError, match="Aucun checkpoint valide"):
        Trainer(tmp_path, DROP, CFG, **QUIET).resume()
    assert not Trainer(tmp_path / "neuf", DROP, CFG, **QUIET).resume()


@pytest.mark.parametrize("cfg,model,data_id", [(replace(CFG, lr=1e-4), DROP, ""), (CFG, replace(DROP, dropout=0.1), ""),
                                               (replace(CFG, max_epochs=9), DROP, ""), (CFG, DROP, "autres données")])
def test_resume_refuses_another_configuration(tmp_path, cfg, model, data_id):
    trained(tmp_path)
    with pytest.raises(ValueError, match="différentes"):
        Trainer(tmp_path, model, cfg, data_id=data_id, **QUIET).resume()


def test_best_must_be_intact(tmp_path):
    trained(tmp_path)
    side = tmp_path / "best.pt.json"
    ok = side.read_text(encoding="utf-8")
    side.write_text(json.dumps({**json.loads(ok), "fingerprint": "x"}), encoding="utf-8")
    with pytest.raises(ValueError, match="autre configuration"):
        Trainer(tmp_path, DROP, CFG, **QUIET).resume()
    side.write_text(json.dumps({**json.loads(ok), "val_wer": 0.01}), encoding="utf-8")
    t = Trainer(tmp_path, DROP, CFG, **QUIET)
    assert t.resume() and t.best_wer == 0.01                                  # un meilleur déjà écrit n'est pas écrasé
    (tmp_path / "best.pt").write_bytes(b"x")
    with pytest.raises(ValueError, match="abîmé"):
        Trainer(tmp_path, DROP, CFG, **QUIET).resume()
    with pytest.raises(ValueError, match="rien n'est exporté"):
        export_best(tmp_path, tmp_path / "m")
    assert not (tmp_path / "m").exists()


def test_states_stay_on_cpu_when_loading(tmp_path, monkeypatch):
    """Sur GPU, charger l'état aléatoire ailleurs que sur le CPU fait planter la reprise."""
    trained(tmp_path)
    real, seen = torch.load, []
    monkeypatch.setattr(torch, "load", lambda *a, **k: seen.append(k.get("map_location")) or real(*a, **k))
    t = Trainer(tmp_path, DROP, CFG, **QUIET)
    t.resume()
    assert seen == ["cpu"]
    got = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: [torch.tensor([7], dtype=torch.uint8)])
    monkeypatch.setattr(torch.cuda, "set_rng_state_all", lambda s: got.extend(s))
    t.save()
    assert Trainer(tmp_path, DROP, CFG, **QUIET).resume() and [int(x) for x in got] == [7]


def test_interrupted_save_keeps_previous(tmp_path, monkeypatch):
    t = trained(tmp_path)
    before = sorted(p.name for p in tmp_path.glob("ckpt_*.pt"))

    def cut(obj, path):
        path.write_bytes(b"partiel")
        raise Cut
    monkeypatch.setattr(torch, "save", cut)
    t.step += 1
    with pytest.raises(Cut):
        t.save()
    assert sorted(p.name for p in tmp_path.glob("ckpt_*.pt")) == before
    assert Trainer(tmp_path, DROP, CFG, **QUIET).resume()


# ------------------------------------------------------------------ valeurs non finies
def test_nan_weights_never_saved(tmp_path):
    t = Trainer(tmp_path, DROP, CFG, **QUIET)
    with torch.no_grad():
        t.model.out.weight.fill_(float("nan"))
    for f in (lambda: t.fit(MIX, MIX[:2]), lambda: t.evaluate({"v": MIX[:2]}), t.save):
        with pytest.raises(NonFinite):
            f()
    assert not list(tmp_path.glob("*.pt"))


def test_nan_weights_not_kept_as_best(tmp_path, monkeypatch):
    t = Trainer(tmp_path, DROP, CFG, **QUIET)
    monkeypatch.setattr(t, "evaluate", lambda v: {"wer": 0.1, "cer": 0.1, "jeux": {}})
    with torch.no_grad():
        t.model.out.weight[0, 0] = float("inf")
    with pytest.raises(NonFinite):
        t._eval_and_keep_best({})
    assert not (tmp_path / "best.pt").exists()


def test_export_refuses_nan(tmp_path):
    m = CTCModel(DROP)
    s = m.state_dict()
    s["out.bias"][0] = float("nan")
    T.save_verified(tmp_path / "best.pt", {"model": s, "config": {}, "alphabet": []})
    with pytest.raises(NonFinite):
        export_best(tmp_path, tmp_path / "m")
    assert not (tmp_path / "m").exists()


def test_nan_audio_and_gradients_stop(tmp_path):
    t = Trainer(tmp_path, DROP, CFG, **QUIET)
    with pytest.raises(NonFinite):
        t.train_step([(np.full(16000, np.nan, dtype=np.float32), "oui")], 1e-3)
    t = Trainer(tmp_path, DROP, CFG, **QUIET)
    t.model.out.weight.register_hook(lambda g: g * float("nan"))
    w = t.model.out.weight.detach().clone()
    with pytest.raises(NonFinite, match="gradients"):
        t.train_step(MIX[:2], 1e-3)
    assert torch.equal(w, t.model.out.weight)


def test_learning_rate_is_really_applied(tmp_path):
    t = Trainer(tmp_path, DROP, CFG, **QUIET)
    before = params(t)
    t.train_step(MIX[:2], 1e-5)
    assert t.opt.param_groups[0]["lr"] == 1e-5
    moved = max(float((a.detach() - b).abs().max()) for (n, a), b in zip(t.model.named_parameters(),
                [q.detach().clone() for q in Trainer(tmp_path, DROP, CFG, **QUIET).model.parameters()]))
    assert 0 < moved < 5e-5 and not torch.equal(before, params(t))


def test_non_finite_loss_stops_even_when_the_gpu_scaler_would_skip_it(tmp_path):
    t = Trainer(tmp_path, DROP, CFG, **QUIET)
    t.scaler = type("S", (), {"is_enabled": lambda s: True, "scale": lambda s, x: x, "unscale_": lambda s, o: None,
                              "step": lambda s, o: None, "update": lambda s: None, "get_scale": lambda s: 1024.0})()
    with pytest.raises(NonFinite, match="perte"):
        t.train_step([(np.full(16000, np.nan, dtype=np.float32), "oui")], 1e-3)


def test_repeated_overflow_stops(tmp_path):
    t = Trainer(tmp_path, DROP, CFG, **QUIET)

    class Scaler:
        scale_ = 2.0
        scale = staticmethod(lambda loss: loss)
        unscale_ = staticmethod(lambda o: None)
        step = staticmethod(lambda o: None)
        is_enabled = staticmethod(lambda: True)

        def update(self):
            self.scale_ /= 2

        def get_scale(self):
            return self.scale_
    t.scaler = Scaler()
    t.train_step(MIX[:2], 1e-3)
    with pytest.raises(NonFinite, match="débordements"):
        t.train_step(MIX[:2], 1e-3)


# ------------------------------------------------------------------ modèle : précision mixte et remplissage
def test_features_finite_in_half_precision():
    m = CTCModel(DROP)
    wav = torch.randn(2, 16000) * 0.0005
    wav[1, 8000:] = 0
    frames = torch.tensor([101, 51])
    with torch.autocast("cpu", dtype=torch.float16):
        f = m.features(wav, frames)
        silence = m.features(torch.zeros(1, 16000), torch.tensor([101]))
    assert f.dtype == torch.float32 and torch.isfinite(f).all() and torch.isfinite(silence).all()
    assert torch.equal(f, m.features(wav, frames)) and not f[1, 51:].any()


def test_log_probs_are_float32_under_autocast():
    m = CTCModel(DROP).eval()
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        lp, _ = m(torch.randn(2, 16000), torch.tensor([16000, 9000]))
    assert lp.dtype == torch.float32 and torch.isfinite(lp).all()


@pytest.mark.parametrize("n", [1, 159, 160, 4000, 16000, 31999, 32000])
@pytest.mark.parametrize("pad", [1, 500, 16000, 96000])
def test_padding_does_not_change_the_result(n, pad):
    torch.manual_seed(0)
    m = CTCModel(replace(DROP, conv_channels=8, hidden=32)).eval()
    a = torch.randn(n) * 0.1
    wav = torch.randn(3, n + pad)
    wav[1] = 0
    wav[1, :n] = a
    with torch.inference_mode():
        alone, l1 = m(a[None], torch.tensor([n]))
        batch, l2 = m(wav, torch.tensor([n + pad, n, n + pad // 2]))
    assert l1[0] == l2[1] == alone.shape[0]
    assert torch.allclose(alone[:, 0], batch[: int(l1[0]), 1], atol=2e-4)


def test_normalisation_uses_real_frames_only():
    f = CTCModel(DROP).features(torch.cat([torch.randn(1, 16000) * 0.1, torch.zeros(1, 48000)], 1), torch.tensor([101]))
    assert abs(float(f[0, :101].mean())) < 1e-3 and abs(float(f[0, :101].std()) - 1) < 1e-2


def test_spec_augment_stays_inside_real_frames():
    np.random.seed(0)
    x = torch.ones(1, 1000, 80)
    frames, hit_t, hit_f = torch.tensor([100]), set(), set()
    for _ in range(300):
        y = spec_augment(x, frames, freq_masks=0)
        rows = (y[0] == 0).all(1).nonzero().flatten().tolist()
        assert all(r < 100 for r in rows)
        hit_t |= set(rows)
        hit_f |= set((spec_augment(x, frames, time_masks=0)[0] == 0).all(0).nonzero().flatten().tolist())
    assert {0, 99} <= hit_t and {0, 79} <= hit_f and x.all()
    assert valid_mask(torch.tensor([2, 0]), 3).tolist() == [[True, True, False], [False] * 3]


def test_model_size_documented():
    assert 7.0e6 < sum(p.numel() for p in CTCModel(STTConfig()).parameters()) < 7.8e6


# ------------------------------------------------------------------ budget
class Fake:
    t = 0.0

    def __call__(self):
        return self.t


def test_clock_persists_and_never_goes_back(tmp_path):
    now, p = Fake(), tmp_path / "gpu.json"
    c = GPUClock(p, 10, now=now)
    with c:
        now.t = 3600
        c.tick()
        now.t = 3630
        c.tick()                                                              # < 60 s : pas d'écriture
        assert json.loads(p.read_text())["secondes"] == 3600
    assert GPUClock(p, 10, now=now).hours == pytest.approx(3630 / 3600)       # fermé proprement
    c = GPUClock(p, 10, now=now)
    c.__enter__()
    now.t += 1000
    c.tick()
    cut = GPUClock(p, 10, now=now)                                            # coupure : intervalle entier ajouté
    assert cut.hours == pytest.approx((3630 + 1000 + 60) / 3600)
    assert cut.remaining == pytest.approx(10 - cut.hours)
    p.write_text("abîmé", encoding="utf-8")
    with pytest.raises(ValueError):
        GPUClock(p, 10)


def test_clock_counts_failed_cells(tmp_path):
    now = Fake()
    with pytest.raises(Cut):
        with GPUClock(tmp_path / "g.json", 1, now=now):
            now.t = 50
            raise Cut
    assert GPUClock(tmp_path / "g.json", 1).hours == pytest.approx(50 / 3600)


def slow(monkeypatch, now, s):
    real = Trainer.train_step

    def step(self, ex, lr):
        now.t += s
        return real(self, ex, lr)
    monkeypatch.setattr(Trainer, "train_step", step)
    ev = Trainer.evaluate

    def evaluate(self, v):
        now.t += 100
        return ev(self, v)
    monkeypatch.setattr(Trainer, "evaluate", evaluate)


def test_budget_stops_and_relaunching_does_nothing(tmp_path, monkeypatch):
    now = Fake()
    slow(monkeypatch, now, 600)
    cfg = replace(CFG, max_epochs=500)

    def launch():
        t = Trainer(tmp_path / "c", DROP, cfg, **QUIET)
        t.resume()
        with GPUClock(tmp_path / "g.json", 2, now=now) as c:
            r = t.fit(MIX, MIX[:2], clock=c, reserve_h=0.2)
        return r, GPUClock(tmp_path / "g.json", 2, now=now).hours
    r, h = launch()
    assert r["raison"] == "budget" and r["step"] == 11 and h <= 2              # évaluations comprises
    evals = (tmp_path / "c/journal_entrainement.jsonl").read_text(encoding="utf-8").count('"evaluation"')
    for _ in range(3):
        r2, h2 = launch()
        assert r2["step"] == r["step"] and h2 == pytest.approx(h)
    assert (tmp_path / "c/journal_entrainement.jsonl").read_text(encoding="utf-8").count('"evaluation"') == evals


def test_lost_ledger_is_refused(tmp_path, monkeypatch):
    now = Fake()
    slow(monkeypatch, now, 60)
    t = Trainer(tmp_path / "c", DROP, CFG, **QUIET)
    with GPUClock(tmp_path / "g.json", 9, now=now) as c:
        t.fit(MIX, [], clock=c)
    (tmp_path / "g.json").unlink()
    t = Trainer(tmp_path / "c", DROP, CFG, **QUIET)
    t.resume()
    assert t.recorded_hours > 0
    with pytest.raises(RuntimeError, match="Compteur GPU"):
        with GPUClock(tmp_path / "g.json", 9, now=now) as c:
            t.fit(MIX, [], clock=c)


def test_finished_training_does_nothing_more(tmp_path):
    n = trained(tmp_path).step
    t = Trainer(tmp_path, DROP, CFG, **QUIET)
    t.resume()
    files = {p: p.stat().st_mtime_ns for p in tmp_path.glob("*.pt")}
    r = t.fit(MIX, MIX[:2])
    assert r["step"] == n and r["raison"] == "termine" and files == {p: p.stat().st_mtime_ns for p in tmp_path.glob("*.pt")}
    assert json.loads((tmp_path / "fin.json").read_text(encoding="utf-8")) == r


def test_after_final_test_only_the_finished_run_is_reread(tmp_path):
    t0 = trained(tmp_path)
    (tmp_path / T.TEST_LOCK).write_text("{}", encoding="utf-8")
    files = {p: p.read_bytes() for p in tmp_path.iterdir()}
    t = Trainer(tmp_path, DROP, CFG, **QUIET)
    t.resume()
    assert t.fit(MIX, MIX[:2])["step"] == t0.step and files == {p: p.read_bytes() for p in tmp_path.iterdir()}
    t.step -= 1
    with pytest.raises(RuntimeError, match="test final"):
        t.fit(MIX, [])
    end = json.loads((tmp_path / "fin.json").read_text(encoding="utf-8"))
    (tmp_path / "fin.json").write_text(json.dumps({**end, "fingerprint": "x"}), encoding="utf-8")
    t.step += 1
    with pytest.raises(RuntimeError, match="test final"):
        t.fit(MIX, [])
    (tmp_path / "fin.json").unlink()
    with pytest.raises(RuntimeError, match="test final"):
        t.fit(MIX, [])


def test_export_is_stable_and_repairs(tmp_path, monkeypatch):
    trained(tmp_path / "c")
    export_best(tmp_path / "c", tmp_path / "m")
    p = tmp_path / "m/model.pt"
    good, real, n = p.read_bytes(), torch.save, []
    monkeypatch.setattr(torch, "save", lambda *a, **k: n.append(1) or real(*a, **k))
    export_best(tmp_path / "c", tmp_path / "m")
    assert not n and p.read_bytes() == good
    p.write_bytes(good[:100])
    export_best(tmp_path / "c", tmp_path / "m")
    assert n and load_checkpoint(tmp_path / "m")
    (tmp_path / "m/config.json").write_text('{"sha256": "vieux"}', encoding="utf-8")
    export_best(tmp_path / "c", tmp_path / "m")
    assert load_checkpoint(tmp_path / "m")


def test_end_marker_removed_when_training_restarts(tmp_path, monkeypatch):
    now = Fake()
    slow(monkeypatch, now, 600)
    with GPUClock(tmp_path / "g.json", 1, now=now) as c:
        Trainer(tmp_path / "c", DROP, CFG, **QUIET).fit(MIX, MIX[:2], clock=c)
    assert (tmp_path / "c/fin.json").exists()
    t = Trainer(tmp_path / "c", DROP, CFG, **QUIET)
    t.resume()
    real, n = Trainer.train_step, []

    def cut(self, ex, lr):
        n.append(1)
        if len(n) == 2:
            raise Cut
        return real(self, ex, lr)
    monkeypatch.setattr(Trainer, "train_step", cut)
    with pytest.raises(Cut):                                                  # budget relevé, puis coupure
        t.fit(MIX, MIX[:2])
    assert not (tmp_path / "c/fin.json").exists()


def test_no_training_after_final_test_opened(tmp_path):
    (tmp_path / T.TEST_LOCK).write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="test final"):
        Trainer(tmp_path, DROP, CFG, **QUIET).fit(MIX, [])


def test_plan_steps_fits_the_budget():
    cfg = TrainConfig(max_epochs=40, eval_every_steps=2000)
    n = plan_steps(9.0, 0.5, 60.0, 1300, cfg)
    assert 9 * 3600 * 0.7 < n * (0.5 + 60 / 2000) < (9 - 0.3) * 3600 * 0.86
    assert plan_steps(9.0, 0.01, 1.0, 1300, cfg) == 40 * 1300
    with pytest.raises(RuntimeError, match="Budget insuffisant"):
        plan_steps(9.0, 10.0, 60.0, 1300, cfg)
    with pytest.raises(RuntimeError, match="Budget insuffisant"):
        plan_steps(0.1, 0.1, 1.0, 10, cfg)


def test_measure_speed_leaves_training_untouched(tmp_path):
    d = [len(a) / 16000 for a, _ in MIX]
    s, e = T.measure_speed(MIX, d, {"v": MIX[:2]}, DROP, CFG, "cpu", tmp_path / "jetable", steps=12, warm=2)
    assert s > 0 and e > 0 and not list((tmp_path / "jetable").glob("*.pt"))


def test_check_resume_passes_and_detects_a_broken_resume(tmp_path, monkeypatch):
    d = [len(a) / 16000 for a, _ in MIX]
    pairs = T.check_resume(MIX, d, DROP, CFG, "cpu", tmp_path / "ok", tol=0)
    assert len(pairs) == 3 and all(a == b for a, b in pairs)
    real = torch.optim.AdamW.load_state_dict
    monkeypatch.setattr(torch, "set_rng_state", lambda s: torch.manual_seed(999))
    monkeypatch.setattr(torch.optim.AdamW, "load_state_dict", lambda self, s: real(self, s))
    with pytest.raises(RuntimeError, match="Reprise différente"):
        T.check_resume(MIX, d, replace(DROP, dropout=0.9), CFG, "cpu", tmp_path / "ko", tol=0)
    monkeypatch.setattr(Trainer, "resume", lambda self: False)
    with pytest.raises(RuntimeError, match="aucun checkpoint"):
        T.check_resume(MIX, d, DROP, CFG, "cpu", tmp_path / "rien")


def test_check_resume_tolerance_and_clock(tmp_path, monkeypatch):
    d, n = [len(a) / 16000 for a, _ in MIX], []
    values = iter([1, 1, 1, 2.0, 2.0, 2.0, 2.08, 2.0, 2.0, 1, 1, 1, 2.0, 2.0, 2.0, 2.0, 2.0, 2.2])
    monkeypatch.setattr(Trainer, "train_step", lambda *a: float(next(values)))
    clock = type("C", (), {"tick": lambda s: n.append(1)})()
    T.check_resume(MIX, d, DROP, CFG, "cpu", tmp_path / "a", clock)
    assert len(n) == 9
    with pytest.raises(RuntimeError, match="Reprise différente"):
        T.check_resume(MIX, d, DROP, CFG, "cpu", tmp_path / "b")


# ------------------------------------------------------------------ données
def test_lazy_dataset_decodes_on_access(tmp_path):
    import soundfile as sf

    buf = io.BytesIO()
    t = np.arange(4000) / 8000                              # 0,5 s à 8 kHz → rééchantillonné à 16 kHz
    sf.write(buf, np.sin(2 * np.pi * 300 * t).astype(np.float32), 8000, format="FLAC")
    ds = LazyAudioDataset([(buf.getvalue(), "oui")], [0.5])
    audio, text = ds[0]
    assert text == "oui" and abs(len(audio) - 8000) <= 2 and audio.dtype == np.float32
    tr = Trainer(tmp_path, TINY, replace(CFG, max_epochs=1), **QUIET)
    assert tr.fit(ds, [], durations=ds.durations)["step"] == 1
    with pytest.raises(ValueError, match="nombre différent"):
        LazyAudioDataset([(b"", "a")], [])
    with pytest.raises(ValueError, match="nombre différent"):
        Trainer(tmp_path / "x", TINY, CFG, **QUIET).fit(ds, [], durations=[1.0, 2.0])
    buf = io.BytesIO()
    sf.write(buf, np.zeros(0, dtype=np.float32), 16000, format="WAV")
    with pytest.raises(ValueError, match="vide"):
        LazyAudioDataset([(buf.getvalue(), "a")], [0.0])[0]


def test_saved_model_loads_for_the_application(tmp_path):
    save_checkpoint(tmp_path, CTCModel(DROP), {})
    assert load_checkpoint(tmp_path)[1]["config"]["hidden"] == 16


# ------------------------------------------------------------------ M0 : régression du 01/12/2026 (échec réel sur T4)
FREQ = {c: 250 + 90 * i for i, c in enumerate("abdeilmnorstu")}


def say(text, rng):
    """Phrase « parlée » contrôlée : une tonalité par lettre, durées variables, léger bruit."""
    out = []
    for c in text:
        n = int(16000 * rng.uniform(0.06, 0.09))
        out += [np.zeros(480) if c == " " else 0.3 * np.sin(2 * np.pi * FREQ[c] * np.arange(n) / 16000), np.zeros(320)]
    return (np.concatenate(out) + rng.normal(0, .003, sum(map(len, out)))).astype("float32")


def phrases():
    rng = np.random.default_rng(0)
    words = ["le", "un", "rue", "lit", "sol", "ami", "nid", "or", "bas", "mur"]
    return [(say(t, rng), t) for t in (" ".join(rng.choice(words, 4)) for _ in range(10))]


def m0_run(tmp_path, schedule):
    cfg = TrainConfig(lr=3e-3, batch_seconds=6, max_epochs=90, eval_every_steps=40, save_every_steps=10**9,
                      save_every_minutes=1e9, augment=False, schedule=schedule)
    t = Trainer(tmp_path / schedule, STTConfig(conv_channels=8, hidden=48, layers=2, dropout=0.1), cfg, **QUIET)
    data = phrases()
    return t.fit(data, data), t, data


def test_m0_failure_reproduced_then_fixed(tmp_path):
    """Même nombre de pas (270), même seuil : le cosinus éteint le taux pendant la sortie du plateau « tout blanc »
    (échec réel sur T4) ; à taux constant après la montée, M0 réussit."""
    ko, t_ko, data = m0_run(tmp_path, "cosinus")
    ok, t_ok, _ = m0_run(tmp_path, "constant")
    assert ko["step"] == ok["step"] == 270
    assert ok["best_wer"] < 0.3 <= ko["best_wer"]
    d_ko, d_ok = t_ko.diagnose(data), t_ok.diagnose(data)
    assert d_ko["blancs"] > 0.9 and d_ko["wer"] >= 0.9                        # le diagnostic montre le plateau
    assert d_ok["wer"] < 0.3 and d_ok["sorties_vides"] == 0


def test_log_shows_loss_and_rate(tmp_path):
    logs = []
    Trainer(tmp_path, TINY, replace(CFG, max_epochs=25), log=logs.append).fit(MIX, [])
    line = next(m for m in logs if " perte " in m).split()
    assert line[0] == "pas" and float(line[3]) > 0 and line[4] == "lr" and 0 < float(line[5]) <= CFG.lr


def test_constant_schedule():
    assert [learning_rate(s, 100, 1e-3, schedule="constant") for s in (0, 7, 8, 50, 99)] == [1.25e-4, 1e-3, 1e-3, 1e-3, 1e-3]
    assert learning_rate(99, 100, 1e-3) < 1e-5
    with pytest.raises(ValueError, match="inconnu"):
        learning_rate(0, 10, 1e-3, schedule="lineaire")


def test_schedule_is_part_of_the_fingerprint(tmp_path):
    assert Trainer(tmp_path / "a", DROP, CFG, **QUIET).fingerprint != \
        Trainer(tmp_path / "b", DROP, replace(CFG, schedule="constant"), **QUIET).fingerprint


def test_diagnose_reports_each_phrase(tmp_path, monkeypatch):
    t = Trainer(tmp_path, DROP, CFG, **QUIET)
    data = [(tone(300, 1.0), "Oui !"), (tone(500, 0.6), "non merci")]
    monkeypatch.setattr(T, "greedy_decode", lambda lp, n: ["oui", ""][: len(n)])
    d = t.diagnose(data)
    a, b = d["phrases"]
    assert (a["reference"], a["prediction"], a["wer"], b["prediction"], b["wer"]) == ("oui", "oui", 0, "", 1)
    assert a["trames"] == 26 and a["caracteres"] == 3 and a["trames_par_caractere"] == pytest.approx(26 / 3)
    assert 0 <= a["blancs"] <= 1 and a["perte_par_caractere"] > 0 and d["sorties_vides"] == 1
    assert d["wer"] == pytest.approx(2 / 3) and t.model.training
