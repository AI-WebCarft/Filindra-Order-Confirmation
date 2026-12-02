"""Validation figée, fuites, test final unique, et EXÉCUTION des vraies cellules du notebook 04 (CPU, modèle minuscule)."""

import csv
import io
import json
import sys
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")
sf = pytest.importorskip("soundfile")
from voice_secretary.data_prep import stt_data as D  # noqa: E402
from voice_secretary.evaluation import stt_final as F  # noqa: E402
from voice_secretary.stt.base import STTModel, STTResult  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / "data" / "manifests"
LEAKED = ["6318_5367_000000", "6318_5367_000001", "6318_5367_000002", "6318_5471_000001", "6318_5471_000002",
          "6318_5565_000000", "6318_5565_000001", "6318_5565_000002"]


# ------------------------------------------------------------------ données réelles (manifests versionnés)
@pytest.fixture(scope="module")
def real():
    fl = D.read_csv(MAN / "fleurs" / "fleurs_fr_fr.csv")
    train = [r["transcript"] for r in D.read_csv(MAN / "mls_plan_b" / "segments_selectionnes.csv")]
    train += [r["transcription"] for r in fl if r["split"] == "train"]
    return train, D.read_csv(MAN / "mls_plan_b" / "dev_manifest.csv"), fl


def test_committed_validation_list_is_the_recomputed_one(real):
    train, dev, fl = real
    v = D.load_validation()
    assert v["mls_dev_exclus"] == D.leaked_ids(train, dev) == LEAKED
    assert v["mls_dev"] == D.select_validation(dev, LEAKED) == D.select_validation(dev[::-1], LEAKED)
    assert v["fleurs_validation"] == D.COUNTS["validation"] == 289
    chosen = [r for r in dev if r["id"] in set(v["mls_dev"])]
    assert len(chosen) == 300 and D.leaked_ids(train, chosen) == []
    n = Counter(r["speaker_id"] for r in chosen)
    assert len(n) == 18 and max(n.values()) - min(n.values()) <= 1


def test_no_leak_to_other_real_sets(real):
    train, _, fl = real
    for rows in ([{"id": r["id"], "transcript": r["transcription"]} for r in fl if r["split"] != "train"],
                 D.read_csv(MAN / "mls_plan_b" / "test_manifest.csv")):
        assert D.leaked_ids(train, rows) == []


def test_inconsistent_validation_file_refused(tmp_path):
    v = D.load_validation()
    for bad in ({**v, "mls_dev": v["mls_dev"][:-1] + [LEAKED[0]]}, {**v, "mls_dev": v["mls_dev"][:-1]},
                {**v, "mls_dev": v["mls_dev"][:-1] + v["mls_dev"][:1]}):
        (tmp_path / "v.json").write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ValueError, match="incohérent"):
            D.load_validation(tmp_path / "v.json")


# ------------------------------------------------------------------ fuites
def test_leak_detection():
    train = ["un deux trois quatre cinq six sept huit neuf dix", "Bonjour, à tous !"]
    rows = [("a", "bonjour à tous"), ("b", "autre phrase"), ("c", "un deux trois quatre cinq six sept huit"),
            ("d", "x y z t u v w " + "un deux trois quatre cinq six sept huit"), ("e", "un deux trois")]
    assert D.leaked_ids(train, [{"id": i, "transcript": t} for i, t in rows]) == ["a", "c"]
    assert "d" in D.leaked_ids(train, [{"id": i, "transcript": t} for i, t in rows], share=0.1)


def ex(i, text="bonjour", audio=None, dur=1.0):
    return D.example(i, audio if audio is not None else i.encode(), text, dur)


def test_check_no_leak_audio_and_text():
    train = [ex("a", "une phrase"), ex("b", "encore une autre")]
    D.check_no_leak(train, {"v": [ex("c", "rien de commun")]})
    with pytest.raises(ValueError, match="audio figure"):
        D.check_no_leak(train, {"v": [ex("c", "rien de commun", audio=b"a")]})
    with pytest.raises(ValueError, match="textes recoupant"):
        D.check_no_leak(train, {"v": [ex("c", "Une phrase !")]})


def test_clean_train():
    rows = [ex("a", dur=20.0), ex("b", dur=20.01), ex("c", audio=b"a"), ex("d")]
    assert [r["id"] for r in D.clean_train(rows)] == ["a", "d"]
    with pytest.raises(ValueError, match="vide"):
        D.clean_train([ex("a", audio=b"")])


def test_validation_sets_complete_only():
    v = {"mls_dev": ["a"], "fleurs_validation": 1}
    assert [r["id"] for r in D.validation_sets([ex("a"), ex("b")], [ex("f")], v)["mls_dev"]] == ["a"]
    for mls, fl in (([ex("b")], [ex("f")]), ([ex("a")], [])):
        with pytest.raises(ValueError, match="incomplète"):
            D.validation_sets(mls, fl, v)


# ------------------------------------------------------------------ faux Drive complet
WORDS = "alpha bravo charlie delta echo foxtrot golf hotel india juliette kilo lima".split()


def wav(k, s=0.5):
    b = io.BytesIO()
    t = np.arange(int(16000 * s)) / 16000
    sf.write(b, 0.3 * np.sin(2 * np.pi * (150 + 3 * k) * t), 16000, format="WAV")
    return b.getvalue()


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def mls_row(i, k):
    return {"id": i, "speaker_id": str(k % 5), "chapter_id": "1", "audio_duration": 0.5,
            "transcript": f"{WORDS[k % 12]} {WORDS[k // 12 % 12]} mls {i[:2]}", "audio": {"bytes": wav(k), "path": "x"}}


@pytest.fixture
def drive(tmp_path):
    d = types.SimpleNamespace(root=tmp_path / "MyDrive" / "VoiceSecretary")
    d.mls, d.man = d.root / "data" / "mls_plan_b", d.root / "manifests" / "mls_plan_b"
    d.mls.mkdir(parents=True)
    segs, shards = [], []
    for p in range(34):
        rows = [mls_row(f"tr_{p}_{j}", 2 * p + j) for j in range(2)]
        path = d.mls / f"part-{p:02d}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path)
        segs += [{k: v for k, v in r.items() if k != "audio"} for r in rows]
        shards.append({"fichier": f"french/train-{p:05d}-of-00034.parquet", "octets_part": path.stat().st_size,
                       "sha256_part": D.sha256(path)})
    write_csv(d.man / "segments_selectionnes.csv", segs)
    write_csv(d.man / "shards.csv", shards)
    for split, off in (("dev", 100), ("test", 200)):
        rows = [mls_row(f"{split}_{j}", off + j) for j in range(6)]
        pq.write_table(pa.Table.from_pylist(rows), d.mls / f"{split}.parquet")
        write_csv(d.man / f"{split}_manifest.csv", [{k: v for k, v in r.items() if k != "audio"} for r in rows])
    d.fleurs, man = {}, []
    for split, off in (("train", 300), ("validation", 400), ("test", 500)):
        d.fleurs[split] = []
        for j in range(5):
            r = {"id": off + j, "num_samples": 8000, "transcription": f"{split} {WORDS[j]} 1 400",
                 "audio": {"bytes": wav(off + j), "path": None}}
            d.fleurs[split].append(r)
            man.append({"split": split, "id": r["id"], "num_samples": 8000, "duree_s": 0.5, "genre": j % 2,
                        "transcription": r["transcription"], "raw_transcription": ""})
    write_csv(d.root / "manifests" / "fleurs" / "fleurs_fr_fr.csv", man)
    d.fleurs_man = D.read_csv(d.root / "manifests" / "fleurs" / "fleurs_fr_fr.csv")
    return d


def test_loading_nominal(drive):
    assert len(D.load_mls_train(drive.mls, drive.man)) == 68
    assert len(D.load_mls_split(drive.mls, drive.man, "dev")) == 6
    rows = D.load_fleurs(drive.fleurs["test"], drive.fleurs_man, "test")
    assert [r["genre"] for r in rows] == ["H", "F", "H", "F", "H"] and rows[0]["duree"] == 0.5


@pytest.mark.parametrize("damage", ["flip", "missing", "extra", "swap", "shards", "manifest", "order"])
def test_altered_mls_refused(drive, damage):
    p, sh = drive.mls / "part-03.parquet", drive.man / "shards.csv"
    if damage == "flip":
        b = bytearray(p.read_bytes())
        b[len(b) // 2] ^= 1
        p.write_bytes(bytes(b))
    elif damage == "missing":
        p.unlink()
    elif damage == "extra":
        (drive.mls / "part-34.parquet").write_bytes(b"x")
    elif damage == "swap":
        p.write_bytes((drive.mls / "part-04.parquet").read_bytes())
    elif damage in ("shards", "order"):
        rows = D.read_csv(sh)
        write_csv(sh, rows[:-1] if damage == "shards" else rows[::-1])
    else:
        rows = D.read_csv(drive.man / "segments_selectionnes.csv")
        rows[0]["transcript"] = "autre"
        write_csv(drive.man / "segments_selectionnes.csv", rows)
    message = {"extra": "inattendues", "shards": "33 lignes", "order": "ordre inattendu",
               "manifest": "différent du manifest"}.get(damage, "part-03")
    with pytest.raises(ValueError, match=message):
        D.load_mls_train(drive.mls, drive.man)


@pytest.mark.parametrize("key,value", [("id", 9), ("num_samples", 1), ("transcription", "autre")])
def test_altered_fleurs_refused(drive, key, value):
    drive.fleurs["test"][2][key] = value
    with pytest.raises(ValueError, match="ligne 2"):
        D.load_fleurs(drive.fleurs["test"], drive.fleurs_man, "test")
    with pytest.raises(ValueError):
        D.load_fleurs(drive.fleurs["train"][:-1], drive.fleurs_man, "train")


def test_altered_dev_refused(drive):
    rows = D.read_csv(drive.man / "dev_manifest.csv")
    write_csv(drive.man / "dev_manifest.csv", rows[:-1])
    with pytest.raises(ValueError, match="MLS dev"):
        D.load_mls_split(drive.mls, drive.man, "dev")


# ------------------------------------------------------------------ test final unique
class Echo(STTModel):
    calls = 0
    text = "alpha"

    def transcribe(self, audio, sr):
        Echo.calls += 1
        return STTResult(self.text, audio.size / sr, "echo")


@pytest.fixture
def final(tmp_path):
    f = types.SimpleNamespace(ckpt=tmp_path / "ckpt", model=tmp_path / "model", res=tmp_path / "r.json")
    f.ckpt.mkdir()
    f.model.mkdir()
    (f.ckpt / "fin.json").write_text('{"raison": "termine", "fingerprint": "F"}')
    (f.ckpt / "best.pt.json").write_text('{"sha256": "S"}')
    (f.model / "config.json").write_text('{"sha256": "S", "fingerprint": "F"}')
    (f.model / "model.pt").write_bytes(b"poids")
    f.lock = f.ckpt / F.TEST_LOCK
    f.open = lambda: F.open_final_test(f.ckpt, f.model, f.res)
    return f


def test_final_test_opens_then_resumes_only_with_same_model(final):
    sha = final.open()
    assert final.lock.exists() and final.open() == sha
    (final.model / "model.pt").write_bytes(b"autres poids")
    with pytest.raises(F.FinalTestRefused, match="autre modèle"):
        final.open()


@pytest.mark.parametrize("path,content", [
    ("ckpt/fin.json", None), ("ckpt/fin.json", '{"raison": "coupure", "fingerprint": "F"}'),
    ("ckpt/fin.json", '{"raison": "termine", "fingerprint": "G"}'), ("ckpt/best.pt.json", None),
    ("ckpt/best.pt.json", '{"sha256": "T"}'), ("model/config.json", None), ("model/config.json", "{}"), ("r.json", "{}"),
])
def test_final_test_refused(final, path, content):
    p = final.ckpt.parent / path
    p.unlink(missing_ok=True)
    if content:
        p.write_text(content)
    with pytest.raises(F.FinalTestRefused):
        final.open()
    assert not final.lock.exists()


def rows_(n=4):
    return [{"id": str(i), "audio": wav(i), "texte": "alpha" if i % 2 else "alpha 12", "genre": "HF"[i % 2]}
            for i in range(n)]


def test_run_final_report(final, tmp_path):
    Echo.calls, ticks = 0, []
    sets = {"fleurs_test": rows_(), "mls_test": [{**r, "genre": None} for r in rows_(2)]}
    out = F.run_final({"a": Echo, "b": Echo}, sets, "sha", tmp_path / "c", final.res, {"x": 1}, lambda: ticks.append(1))
    assert Echo.calls == 2 * (4 + 1 + 2 + 1) and len(ticks) == 12
    r = out["resultats"]["a"]["fleurs_test"]
    assert r["n"] == 4 and r["par_genre"]["F"]["wer"] == 0 and r["par_genre"]["H"]["wer"] > 0
    assert r["exactitude_nombres"] == 0 and r["rtf"] > 0 and r["audio_h"] == pytest.approx(2 / 3600)
    assert out["benchmark_commun"] == "fleurs_test" and out["complementaires"] == ["mls_test"]
    assert json.loads(final.res.read_text(encoding="utf-8")) == out
    with pytest.raises(F.FinalTestRefused, match="déjà écrit"):
        F.run_final({"a": Echo}, sets, "sha", tmp_path / "c", final.res, {"x": 1})


def test_rtf_excludes_decoding_and_warmup(tmp_path, monkeypatch):
    t = types.SimpleNamespace(v=0.0)

    class Slow(Echo):
        def transcribe(self, audio, sr):
            t.v += 0.25
            return super().transcribe(audio, sr)
    real = F.decode

    def decode(b):
        t.v += 100
        return real(b)
    monkeypatch.setattr(F, "decode", decode)
    lines = F.transcribe_set(Slow(), rows_(), tmp_path / "c.json", "k", now=lambda: t.v)
    assert F.summarize(lines)["rtf"] == pytest.approx(0.5)


def test_transcriptions_survive_a_cut_and_never_mix_models(tmp_path):
    Echo.calls = 0
    a = F.transcribe_set(Echo(), rows_(), tmp_path / "c.json", "k")
    n = Echo.calls
    assert F.transcribe_set(Echo(), rows_(), tmp_path / "c.json", "k") == a and Echo.calls == n
    for rows, key in ((rows_(), "autre"), (rows_(3), "k")):
        with pytest.raises(F.FinalTestRefused, match="autre modèle"):
            F.transcribe_set(Echo(), rows, tmp_path / "c.json", key)


# ------------------------------------------------------------------ Whisper : audio de plus de 30 s
@pytest.mark.parametrize("seconds,long", [(29.9, False), (30.0, False), (30.1, True), (33.5, True)])
def test_whisper_uses_long_decoding_above_30s(seconds, long):
    from voice_secretary.stt.whisper_stt import WhisperSTT

    import torch
    w = WhisperSTT.__new__(WhisperSTT)
    w._torch, w.device, w.name, calls = torch, "cpu", "whisper-base", []

    class P:
        def __call__(self, x, **k):
            calls.append(k)
            return types.SimpleNamespace(input_features=torch.zeros(1), attention_mask=torch.ones(1))

        def batch_decode(self, ids, **k):
            return [" texte "]
    w.processor = P()
    w.model = types.SimpleNamespace(generate=lambda f, **k: calls.append(k))
    r = w.transcribe(np.zeros(int(16000 * seconds), dtype=np.float32), 16000)
    assert r.text == "texte" and calls[1]["language"] == "fr"
    assert (calls[0].get("truncation") is False) == long == bool(calls[1].get("return_timestamps"))


# ------------------------------------------------------------------ vraies cellules du notebook 04
TINY = "STTConfig(conv_channels=4, hidden=8, layers=1, dropout=0.0)"


@pytest.fixture
def nb(drive, tmp_path, monkeypatch):
    local, vs = tmp_path / "work", tmp_path / "vs"
    monkeypatch.setattr(sys, "path", sys.path[:])
    n = types.SimpleNamespace(drive=drive, local=local, loads=[], whisper=0, vs=vs)

    class DS(list):
        def cast_column(self, *a):
            return self

    def load_dataset(repo, cfg, split, revision, cache_dir):
        n.loads.append(split)
        return DS(drive.fleurs[split])

    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
    module("google")
    module("google.colab", drive=types.SimpleNamespace(mount=lambda p: None))
    module("datasets", load_dataset=load_dataset, Audio=lambda decode: None)
    module("transformers", __version__="test")
    saved = [k for k in sys.modules if k.startswith("voice_secretary")]
    for k in saved:
        monkeypatch.delitem(sys.modules, k)
    cells = []
    for c in json.loads((ROOT / "notebooks" / "04_stt_scratch_train.ipynb").read_text(encoding="utf-8"))["cells"]:
        if c["cell_type"] == "code":
            src = "".join(x for x in c["source"] if not x.startswith("!"))
            for a, b in (("/content/drive/MyDrive", drive.root.parent.as_posix()), ("/content/work", local.as_posix()),
                         ("/content/vs", vs.as_posix())):
                src = src.replace(a, b)
            cells.append(src)

    def run(approved=True, test=False, m0=99, stop=None, budget=10.0, etape="entrainement", edit=lambda s: s):
        import shutil
        shutil.rmtree(local, ignore_errors=True)
        for k in [k for k in sys.modules if k.startswith("voice_secretary")]:
            del sys.modules[k]
        ns = {}
        subs = [("assert DEVICE ==", "assert True or DEVICE =="), ("STTConfig()", TINY),
                ("v = D.load_validation()", "v = {'mls_dev': ['dev_0', 'dev_1', 'dev_2'], 'fleurs_validation': 5}\n"
                 "D.COUNTS = {'train': 5, 'validation': 5, 'test': 5}"),
                ("M0_MAX_WER = 0.3", f"M0_MAX_WER = {m0}"), ("max_epochs=300", "max_epochs=2"),
                ("batch_seconds=160, max_epochs=40", "batch_seconds=8, max_epochs=6"),
                ("from voice_secretary.stt.whisper_stt import WhisperSTT", "WhisperSTT = FakeWhisper")]
        if approved:
            subs += [("GPU_APPROUVE = False", "GPU_APPROUVE = True"), ("HOURS_BUDGET = None", f"HOURS_BUDGET = {budget}")]
        if etape != "essai":
            subs.append(('ETAPE = "essai"  ', f'ETAPE = "{etape}"  '))
        if test:
            subs.append(("EVALUER_TEST = False ", "EVALUER_TEST = True "))

        class FakeWhisper:
            def __init__(self, name, device, revision):
                n.whisper += 1

            def transcribe(self, audio, sr):
                return types.SimpleNamespace(text="test alpha mille quatre cents")
        ns["FakeWhisper"] = FakeWhisper
        done = Counter()
        for i, src in enumerate(cells):
            for a, b in subs:
                done[a] += src.count(a) > 0
                src = src.replace(a, b)
            exec(compile(edit(src), f"notebook04-{i}", "exec"), ns)
            if stop is not None and i == stop:
                break
        else:
            assert all(done[a] for a, _ in subs), done
        return ns
    n.run = run
    yield n
    for k in [k for k in sys.modules if k.startswith("voice_secretary")]:
        del sys.modules[k]


def test_nothing_runs_without_approval(nb):
    with pytest.raises(AssertionError, match="non approuvé"):
        nb.run(approved=False)
    assert not nb.loads and not (nb.drive.root / "checkpoints").exists()


def test_m0_failure_stops_everything(nb):
    with pytest.raises(AssertionError, match="M0 NON ATTEINT"):
        nb.run(m0=0.0)
    diag = json.loads((nb.drive.root / "checkpoints/stt_scratch/m0_diagnostic.json").read_text(encoding="utf-8"))
    assert len(diag["phrases"]) == 20 and {"reference", "prediction", "blancs", "trames_par_caractere"} <= set(diag["phrases"][0])
    assert diag["resultat"]["best_wer"] >= 0 and "perte_par_caractere" in diag["phrases"][0]
    assert not list((nb.drive.root / "checkpoints").rglob("*.pt")) and not (nb.drive.root / "models").exists()
    assert json.loads((nb.drive.root / "checkpoints" / "gpu_stt.json").read_text())["secondes"] > 0


def test_full_notebook_then_rerun_then_single_final_test(nb):
    before = {p: p.read_bytes() for p in nb.drive.mls.glob("*")}
    ns = nb.run()
    assert Path(ns["D"].__file__).is_relative_to(nb.vs)
    assert ns["result"]["raison"] == "termine" and "test" not in nb.loads and nb.whisper == 0
    ck = nb.drive.root / "checkpoints" / "stt_scratch"
    assert not (ck / F.TEST_LOCK).exists() and (nb.drive.root / "models/stt_scratch/model.pt").exists()
    sha = D.sha256(nb.drive.root / "models/stt_scratch/model.pt")
    again = nb.run()                                                          # « Tout exécuter » une deuxième fois
    assert again["result"]["step"] == ns["result"]["step"] and "test" not in nb.loads
    assert D.sha256(nb.drive.root / "models/stt_scratch/model.pt") == sha
    rep = nb.run(test=True)["report"]
    assert set(rep["resultats"]) == {"stt-scratch", "whisper-base"} and nb.whisper == 1
    assert rep["resultats"]["whisper-base"]["fleurs_test"]["exactitude_nombres"] == 1.0
    assert set(rep["resultats"]["stt-scratch"]["fleurs_test"]["par_genre"]) == {"F", "H"}
    assert rep["resultats"]["stt-scratch"]["mls_test"]["n"] == 6
    with pytest.raises(RuntimeError, match="test final"):
        nb.run(test=True)
    assert before == {p: p.read_bytes() for p in nb.drive.mls.glob("*")}


def test_cut_in_the_middle_then_resume(nb):
    def cut(src):
        return src.replace("with clock:\n    result", "import voice_secretary.training.stt_train as ST\n"
                           "real = ST.Trainer.train_step\ncount = []\n"
                           "def step(self, ex, lr):\n    count.append(1)\n"
                           "    if len(count) > 9: raise KeyboardInterrupt\n    return real(self, ex, lr)\n"
                           "ST.Trainer.train_step = step\ntrainer.cfg.save_every_steps = 4\nwith clock:\n    result")
    with pytest.raises(KeyboardInterrupt):
        nb.run(edit=cut)
    assert not (nb.drive.root / "models").exists()
    ns = nb.run()
    assert ns["trainer"].resumed and ns["result"]["raison"] == "termine"


def test_changed_data_after_planning_refused(nb):
    with pytest.raises(Exception, match="ESSAI TERMINÉ"):
        nb.run(etape="essai", budget=1.0)
    nb.run(stop=6)
    nb.drive.fleurs["train"][0]["transcription"] = "autre texte"
    write_csv(nb.drive.root / "manifests" / "fleurs" / "fleurs_fr_fr.csv",
              [{**m, "transcription": "autre texte"} if (m["split"], m["id"]) == ("train", "300") else m
               for m in nb.drive.fleurs_man])
    with pytest.raises(AssertionError, match="données ont changé"):
        nb.run()


def trial(nb, **k):
    with pytest.raises(Exception, match="ESSAI TERMINÉ") as e:
        nb.run(etape="essai", **{"budget": 1.0, **k})
    assert type(e.value).__name__ == "EssaiTermine"


def test_trial_is_the_default_and_stops_before_training(nb, capsys):
    trial(nb)
    ck = nb.drive.root / "checkpoints" / "stt_scratch"
    assert sorted(p.name for p in ck.iterdir()) == ["m0.json", "m0_diagnostic.json", "vitesse.json"]     # ni plan, ni checkpoint, ni modèle
    assert not (nb.drive.root / "models").exists() and "test" not in nb.loads and nb.whisper == 0
    m = json.loads((ck / "vitesse.json").read_text(encoding="utf-8"))
    assert m["s_par_pas"] > 0 and m["s_par_validation"] > 0 and len(m["pertes_reprise"]) == 3 and m["gpu"] == "cpu"
    out = capsys.readouterr().out
    assert all(f"plafond {h} h →" in out for h in (4, 6, 8, 10, 12))
    assert json.loads((ck.parent / "gpu_stt.json").read_text())["secondes"] > 0


def test_trial_reads_approval_first(nb):
    with pytest.raises(AssertionError, match="non approuvé"):
        nb.run(approved=False, etape="essai")


@pytest.mark.parametrize("k,msg", [({"budget": 1.01}, "1 h de GPU"), ({"budget": 1.0, "test": True}, "sans test"),
                                   ({"etape": "autre"}, "autre")])
def test_trial_limits(nb, k, msg):
    with pytest.raises(AssertionError, match=msg):
        nb.run(**{"etape": "essai", **k})
    assert not nb.loads and not (nb.drive.root / "checkpoints").exists()


def test_trial_then_training_counts_its_time_and_reuses_measures(nb):
    trial(nb)
    ck = nb.drive.root / "checkpoints" / "stt_scratch"
    led = ck.parent / "gpu_stt.json"
    led.write_text(json.dumps({**json.loads(led.read_text()), "secondes": 1800}))
    before = (ck / "vitesse.json").read_bytes()
    trial(nb)                                                                 # relancé : rien n'est remesuré
    assert (ck / "vitesse.json").read_bytes() == before
    assert json.loads(led.read_text())["secondes"] == 1800
    ns = nb.run()
    assert (ck / "vitesse.json").read_bytes() == before and ns["plan"]["gpu"] == "cpu"
    assert ns["result"]["raison"] == "termine" and ns["clock"].hours > 0.5


def test_other_gpu_is_measured_again(nb):
    trial(nb)
    f = nb.drive.root / "checkpoints/stt_scratch/vitesse.json"
    f.write_text(json.dumps({**json.loads(f.read_text(encoding="utf-8")), "gpu": "T4", "s_par_pas": 999}))
    trial(nb)
    assert json.loads(f.read_text(encoding="utf-8"))["gpu"] == "cpu"
    f.write_text(json.dumps({**json.loads(f.read_text(encoding="utf-8")), "data_id": "x", "s_par_pas": 999}))
    trial(nb)
    assert json.loads(f.read_text(encoding="utf-8"))["s_par_pas"] < 999


def test_budget_too_small_is_refused(nb):
    with pytest.raises(RuntimeError, match="Budget insuffisant"):
        nb.run(budget=0.21)


def test_final_test_not_opened_without_budget_left(nb):
    nb.run()
    led = nb.drive.root / "checkpoints" / "gpu_stt.json"
    led.write_text(json.dumps({**json.loads(led.read_text()), "secondes": 9.6 * 3600}))
    with pytest.raises(AssertionError, match="Budget GPU insuffisant"):
        nb.run(test=True)
    assert "test" not in nb.loads and not (nb.drive.root / "checkpoints/stt_scratch" / F.TEST_LOCK).exists()


def test_final_test_interrupted_by_budget_can_resume(nb):
    nb.run()
    with pytest.raises(AssertionError, match="épuisé pendant le test"):
        nb.run(test=True, edit=lambda s: s.replace("    report = run_final", "    clock.limit_h = 0\n        report = run_final")
               if "    report = run_final" in s else s)
    assert not (nb.drive.root / "manifests/stt_test_final.json").exists()
    assert nb.run(test=True)["report"]["resultats"]


def test_missing_fleurs_rows_stop_even_if_the_manifest_agrees(nb):
    nb.drive.fleurs["train"].pop()
    write_csv(nb.drive.root / "manifests" / "fleurs" / "fleurs_fr_fr.csv",
              [m for m in nb.drive.fleurs_man if (m["split"], m["id"]) != ("train", "304")])
    with pytest.raises(AssertionError, match="train"):
        nb.run()


def test_leak_stops_before_gpu(nb):
    nb.drive.fleurs["validation"][0]["audio"] = nb.drive.fleurs["train"][0]["audio"]
    with pytest.raises(ValueError, match="audio figure"):
        nb.run()
    assert not (nb.drive.root / "checkpoints").exists()


def test_m0_uses_a_constant_rate_and_keeps_its_threshold(nb):
    """Correction de l'échec réel sur T4 : même seuil (0,3), même nombre de pas, taux constant après la montée."""
    ns = nb.run(stop=4)
    assert ns["m0_cfg"].schedule == "constant" and ns["m0_cfg"].max_epochs == 2              # 300 dans le notebook
    src = json.loads((ROOT / "notebooks" / "04_stt_scratch_train.ipynb").read_text(encoding="utf-8"))
    code = "".join("".join(c["source"]) for c in src["cells"])
    assert "M0_MAX_WER = 0.3" in code and "max_epochs=300" in code and 'schedule="constant"' in code
