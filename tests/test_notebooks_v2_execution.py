"""EXÉCUTION des vraies cellules des notebooks 03b (Common Voice) et 04b (réentraînement), sur CPU, modèle minuscule.

Même principe que tests/test_stt_data.py pour le notebook 04 : faux Drive, faux Colab, vraies cellules.
"""

import importlib.util
import io
import json
import sys
import tarfile
import types
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")
sf = pytest.importorskip("soundfile")
from voice_secretary.data_prep import stt_data as D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("_faux_drive_stt", ROOT / "tests" / "test_stt_data.py")
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
TINY, drive, wav, write_csv = _base.TINY, _base.drive, _base.wav, _base.write_csv     # même faux Drive que le 04
TINY_CFG = dict(sample_rate=16000, n_mels=80, n_fft=400, hop=160, conv_channels=4, hidden=8, layers=1, dropout=0.0)


def cells_of(name, drive_root, local, vs):
    out = []
    for c in json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))["cells"]:
        if c["cell_type"] == "code":
            src = "".join(x for x in c["source"] if not x.startswith("!"))
            for a, b in (("/content/drive/MyDrive", drive_root.parent.as_posix()), ("/content/work", local.as_posix()),
                         ("/content/vs", vs.as_posix())):
                src = src.replace(a, b)
            out.append(src)
    return out


@pytest.fixture
def colab(monkeypatch, drive):
    monkeypatch.setattr(sys, "path", sys.path[:])

    class DS(list):
        def cast_column(self, *a):
            return self

    loads = []

    def load_dataset(repo, cfg, split, revision, cache_dir):
        loads.append(split)
        return DS(drive.fleurs[split])

    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
    module("google")
    module("google.colab", drive=types.SimpleNamespace(mount=lambda p: None))
    module("datasets", load_dataset=load_dataset, Audio=lambda decode: None)
    module("transformers", __version__="test")
    module("IPython")
    module("IPython.display", Audio=lambda data: None, display=lambda x: None)
    yield loads
    for k in [k for k in sys.modules if k.startswith("voice_secretary")]:
        del sys.modules[k]


def execute(cells, subs, edit=lambda s: s, stop=None):
    for k in [k for k in sys.modules if k.startswith("voice_secretary")]:
        del sys.modules[k]
    ns, done = {}, Counter()
    for i, src in enumerate(cells):
        for a, b in subs:
            done[a] += src.count(a) > 0
            src = src.replace(a, b)
        exec(compile(edit(src), f"cellule-{i}", "exec"), ns)
        if stop is not None and i == stop:
            return ns
    assert all(done[a] for a, _ in subs), done
    return ns


# ====================================================================== 03b : Common Voice
def cv_archive(path, bench_sentence="Oui, je confirme."):
    """Petite archive au format Common Voice : fr/{train,dev,test,clip_durations}.tsv et fr/clips/*.mp3."""
    files, durations = {}, []
    tsv = {"train": [], "dev": [], "test": []}
    for split, spk, n in (("train", ["a", "b", "c"], 4), ("dev", ["d", "e"], 3), ("test", ["f"], 2)):
        for s in spk:
            for k in range(n):
                name = f"common_voice_fr_{split}_{s}{k}.mp3"
                files[name] = wav(len(files), 1.2)
                tsv[split].append((f"client_{s}", name, f"phrase {split} {s} numéro {k}"))
                durations.append((name, 1200))
    files["common_voice_fr_train_banc.mp3"] = wav(99, 1.2)
    tsv["train"].append(("client_a", "common_voice_fr_train_banc.mp3", bench_sentence))
    durations.append(("common_voice_fr_train_banc.mp3", 1200))
    with tarfile.open(path, "w:gz") as tar:
        def add(name, data):
            info = tarfile.TarInfo(f"cv-corpus-test/fr/{name}")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for split, rows in tsv.items():
            add(f"{split}.tsv", ("client_id\tpath\tsentence\tup_votes\n"
                                 + "".join(f"{c}\t{p}\t{s}\t2\n" for c, p, s in rows)).encode())
        add("clip_durations.tsv", ("clip\tduration[ms]\n" + "".join(f"{p}\t{d}\n" for p, d in durations)).encode())
        for name, data in files.items():
            add(f"clips/{name}", data)
    return tsv


@pytest.fixture
def nb03b(colab, drive, tmp_path):
    local, vs = tmp_path / "work", tmp_path / "vs"
    local.mkdir()
    tsv = cv_archive(local / "common_voice_fr.tar.gz")
    cells = cells_of("03b_stt_common_voice.ipynb", drive.root, local, vs)
    subs = [("CV_APPROUVE = False", "CV_APPROUVE = True"),
            ("HEURES_CV, MINUTES_PAR_LOCUTEUR, N_DEV = 60.0, 20.0, 400",
             "HEURES_CV, MINUTES_PAR_LOCUTEUR, N_DEV = 1.0, 1.0, 4")]
    return types.SimpleNamespace(run=lambda **k: execute(cells, k.pop("subs", subs), **k), tsv=tsv, local=local,
                                 drive=drive)


def test_03b_needs_approval(nb03b):
    with pytest.raises(AssertionError, match="non approuvé"):
        nb03b.run(subs=[])


def test_03b_selects_writes_and_rereads(nb03b):
    ns = nb03b.run()
    out = nb03b.drive.root / "data" / "common_voice_fr"
    m = json.loads((out / "manifest_parts.json").read_text(encoding="utf-8"))
    assert m == json.loads((nb03b.drive.root / "manifests/common_voice_fr/manifest_parts.json").read_text("utf-8"))
    train, dev = D.load_parts(out / "train", m["train"]), D.load_parts(out / "dev", m["dev"])
    assert len(dev) == 4 and {r["locuteur"] for r in dev} == {"client_d", "client_e"}
    assert {r["locuteur"] for r in train} == {"client_a", "client_b", "client_c"} and len(train) == 12
    assert not any("confirme" in r["texte"] for r in train)                 # phrase du banc écartée
    extracted = {p.name for p in (nb03b.local / "cv_clips").iterdir()}
    assert not any("_test_" in n for n in extracted)                        # test.tsv jamais utilisé
    assert m["heures_train"] == round(12 * 1.2 / 3600, 2) and ns["m"]["clips_dev"] == 4
    assert m["archive"] is None and m["dossier_corpus"] == ["cv-corpus-test"]   # archive fournie sans la cellule B
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    (nb03b.local / "common_voice_fr.tar.gz").unlink()                       # relancé : rien n'est retéléchargé
    nb03b.run()
    assert before == {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}


def test_03b_damaged_part_is_refused(nb03b):
    nb03b.run()
    part = nb03b.drive.root / "data/common_voice_fr/train/part-00.parquet"
    part.write_bytes(part.read_bytes()[:-10])
    with pytest.raises(ValueError, match="part-00"):
        nb03b.run()



class FakeStorage:
    """Faux API Mozilla Data Collective + faux stockage signé : coupe la première réponse à mi-chemin."""

    def __init__(self, data, *, api_status=200, checksum=None, cut=True, extra=None):
        import hashlib, urllib3
        self.data, self.api_status, self.cut, self.gets, self.posts = data, api_status, cut, [], []
        self.payload = {"downloadUrl": "https://stockage.example/cv.tar.gz?X-Amz-Signature=SIGNATURE-SECRETE",
                        "filename": "common-voice-scripted-speech-28-0-french-dace965c.tar.gz",
                        "sizeBytes": len(data), "expiresAt": "2099-01-01T00:00:00.000Z",
                        "checksum": checksum or hashlib.sha256(data).hexdigest(), **(extra or {})}
        self.error = urllib3.exceptions.ProtocolError("coupure simulée")

    def module(self):
        storage = self

        class Resp:
            def __init__(self, status, headers=None, body=b"", payload=None, fail=False):
                self.status_code, self.headers, self._payload = status, headers or {}, payload
                self.raw = types.SimpleNamespace(stream=lambda n, decode_content: self._chunks(body, fail))

            @staticmethod
            def _chunks(body, fail):
                yield body
                if fail:
                    raise storage.error

            def json(self):
                return self._payload

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def post(url, headers, timeout):
            storage.posts.append((url, headers["Authorization"]))
            return Resp(storage.api_status, payload=storage.payload)

        def get(url, headers, stream, timeout):
            start = int(headers["Range"].split("=")[1].rstrip("-"))
            storage.gets.append(start)
            n = len(storage.data)
            if storage.cut and len(storage.gets) == 1:
                return Resp(200, {"Content-Length": str(n)}, storage.data[:n // 2], fail=True)
            return Resp(206, {"Content-Range": f"bytes {start}-{n - 1}/{n}", "Content-Length": str(n - start)},
                        storage.data[start:])

        return types.SimpleNamespace(post=post, get=get, RequestException=OSError)


@pytest.fixture
def api(nb03b, monkeypatch, capsys):
    import getpass, shutil as sh, time as tm
    arch = nb03b.local / "common_voice_fr.tar.gz"
    data = arch.read_bytes()
    arch.unlink()
    monkeypatch.setattr(getpass, "getpass", lambda prompt: "CLE-API-SECRETE")
    monkeypatch.setattr(tm, "sleep", lambda s: None)
    free = {"octets": 10**12}
    real = sh.disk_usage
    monkeypatch.setattr(sh, "disk_usage", lambda p: real(p)._replace(free=free["octets"]))

    def use(**k):
        st = FakeStorage(data, **k)
        monkeypatch.setitem(sys.modules, "requests", st.module())
        return st
    return types.SimpleNamespace(use=use, data=data, arch=arch, free=free, capsys=capsys)


def test_03b_api_download_resumes_and_feeds_selection(nb03b, api):
    st = api.use()
    nb03b.run()
    out = api.capsys.readouterr()
    assert st.posts == [("https://mozilladatacollective.com/api/datasets/cmxnx2e4900g107o0qec27lcb/download",
                         "Bearer CLE-API-SECRETE")]
    assert st.gets == [0, len(api.data) // 2]                          # reprise exactement après la coupure
    assert api.arch.read_bytes() == api.data
    assert "SHA256 conforme" in out.out and "Structure compatible" in out.out
    for secret in ("SIGNATURE-SECRETE", "CLE-API-SECRETE", "X-Amz"):
        assert secret not in out.out + out.err
        assert secret not in (nb03b.local / "cv_telechargement.json").read_text(encoding="utf-8")
    m = json.loads((nb03b.drive.root / "data/common_voice_fr/manifest_parts.json").read_text(encoding="utf-8"))
    assert m["archive"] == {"filename": "common-voice-scripted-speech-28-0-french-dace965c.tar.gz",
                            "sizeBytes": len(api.data), "checksum": st.payload["checksum"],
                            "checksum_verifie": "sha256"}
    assert m["dossier_corpus"] == ["cv-corpus-test"]


def test_03b_api_bad_checksum_keeps_partial_and_stops(nb03b, api):
    api.use(checksum="0" * 64, cut=False)
    with pytest.raises(RuntimeError, match="SHA256 différent"):
        nb03b.run()
    assert not api.arch.exists() and (nb03b.local / "common_voice_fr.tar.gz.part").exists()
    assert not (nb03b.drive.root / "data/common_voice_fr").exists()


def test_03b_api_stops_before_download_if_disk_is_short(nb03b, api):
    st = api.use()
    api.free["octets"] = 8 * 10**9                                     # moins que la marge exigée
    with pytest.raises(RuntimeError, match="Espace disque insuffisant"):
        nb03b.run()
    assert st.gets == [] and not api.arch.exists()


@pytest.mark.parametrize("status, why", [(401, "clé API"), (403, "conditions"), (429, "quota")])
def test_03b_api_refusal_is_explained_without_the_key(nb03b, api, status, why):
    api.use(api_status=status)
    with pytest.raises(RuntimeError, match=why) as e:
        nb03b.run()
    assert "CLE-API-SECRETE" not in str(e.value)


def test_03b_api_wrong_archive_is_refused(nb03b, api):
    st = api.use(extra={"filename": "common-voice-scripted-speech-27-0-french.tar.gz"})
    with pytest.raises(RuntimeError, match="au lieu de"):
        nb03b.run()
    assert st.gets == []


# ====================================================================== 04b : réentraînement
def export_v1(root):
    """Faux « modèle actuel » de l'application : même architecture minuscule que les cellules modifiées."""
    import torch

    from voice_secretary.stt.scratch_model import ALPHABET, CTCModel, STTConfig
    from voice_secretary.training.stt_train import file_sha256

    folder = root / "models" / "stt_scratch"
    folder.mkdir(parents=True)
    torch.manual_seed(0)
    torch.save(CTCModel(STTConfig(**TINY_CFG)).state_dict(), folder / "model.pt")
    sha = file_sha256(folder / "model.pt")
    (folder / "config.json").write_text(json.dumps({"config": TINY_CFG, "alphabet": ALPHABET, "val_wer": 0.62,
                                                    "model_sha256": sha}), encoding="utf-8")
    return sha


def add_cv(root, local):
    clips = local / "clips_cv"
    clips.mkdir(parents=True)
    rows = {"train": [], "dev": []}
    for split, n in (("train", 6), ("dev", 3)):
        for k in range(n):
            name = f"{split}{k}.mp3"
            (clips / name).write_bytes(wav(600 + 10 * k + (split == "dev"), 0.6))
            rows[split].append({"id": f"cv-{split}{k}", "path": name, "texte": f"court {split} numéro {k}",
                                "duree": 0.6, "locuteur": f"{split}-{k % 2}"})
    out = root / "data" / "common_voice_fr"
    m = {s: D.write_parts(rows[s], clips, out / s) for s in rows}
    (out / "manifest_parts.json").write_text(json.dumps(m), encoding="utf-8")


def add_domain(root, rows):
    folder = root / "data" / "domaine"
    folder.mkdir(parents=True)
    lines = []
    for k, (texte, loc, jeu) in enumerate(rows):
        (folder / f"d{k}.wav").write_bytes(wav(700 + k, 0.7))
        lines.append({"fichier": f"d{k}.wav", "texte": texte, "locuteur": loc, "jeu": jeu})
    write_csv(folder / "manifest.csv", lines)


DOMAIN = [("mon code postal est trente mille", "A", "train"), ("Oui, je confirme.", "A", "train"),
          ("le numéro est mille quarante deux", "B", "validation")]


@pytest.fixture
def nb04b(colab, drive, tmp_path):
    local, vs = tmp_path / "work", tmp_path / "vs"
    sha = export_v1(drive.root)
    add_cv(drive.root, tmp_path)
    add_domain(drive.root, DOMAIN)
    cells = cells_of("04b_stt_scratch_v2.ipynb", drive.root, local, vs)
    base = [("assert DEVICE ==", "assert True or DEVICE =="), ("STTConfig()", TINY),
            ("v = D.load_validation()", "v = {'mls_dev': ['dev_0', 'dev_1', 'dev_2'], 'fleurs_validation': 5}\n"
             "D.COUNTS = {'train': 5, 'validation': 5, 'test': 5}"),
            ("M0_MAX_WER = 0.3", "M0_MAX_WER = 99"), ("max_epochs=300", "max_epochs=2"),
            ("batch_seconds=160, max_epochs=20", "batch_seconds=8, max_epochs=4"),
            ("62f8c94de45ab4014c8396c7f05b5f0802daed9cac0340ede9a0a0fef70c0270", sha),
            ("GPU_APPROUVE = False", "GPU_APPROUVE = True"),
            ("select_on=SELECT_ON)", "select_on=SELECT_ON, log_loss_every=4)")]

    def run(etape="entrainement", budget=10.0, extra=(), **k):
        import shutil
        shutil.rmtree(local, ignore_errors=True)
        subs = base + [("HOURS_BUDGET = None", f"HOURS_BUDGET = {budget}")] + list(extra)
        if etape != "essai":
            subs.append(('ETAPE = "essai"  ', f'ETAPE = "{etape}"  '))
        return execute(cells, subs, **k)
    return types.SimpleNamespace(run=run, drive=drive, loads=colab)


def journal(folder):
    return [json.loads(x) for x in (folder / "journal_entrainement.jsonl").read_text(encoding="utf-8").splitlines()]


def test_04b_retrains_from_the_current_model_without_touching_it(nb04b):
    root = nb04b.drive.root
    v1 = {p.name: p.read_bytes() for p in (root / "models/stt_scratch").iterdir()}
    ns = nb04b.run()
    assert ns["result"]["raison"] == "termine" and "test" not in nb04b.loads
    assert ns["SELECT_ON"] == ("fleurs_validation", "cv_dev", "domaine")
    assert not any(D.normalized(r["texte"]) in D.bench_texts() for r in ns["train_rows"])
    assert {r["id"] for r in ns["train_rows"]} >= {"cv-train0", "dom-d0"} and "dom-d1" not in {r["id"] for r in ns["train_rows"]}
    ck = root / "checkpoints" / "stt_scratch_v2"
    j = journal(ck)
    assert j[0]["event"] == "depart" and j[0]["val_wer_depart"] == 0.62
    assert any(e["event"] == "perte" for e in j)
    assert all("entrainement" in e for e in j if e["event"] == "evaluation")
    cmp = json.loads((ck / "comparaison_v1_v2.json").read_text(encoding="utf-8"))
    assert set(cmp["jeux"]) == {"mls_dev", "fleurs_validation", "cv_dev", "domaine"}
    assert (root / "models/stt_scratch_v2/model.pt").exists()
    assert v1 == {p.name: p.read_bytes() for p in (root / "models/stt_scratch").iterdir()}
    assert (root / "checkpoints/gpu_stt_v2.json").exists() and not (root / "checkpoints/gpu_stt.json").exists()
    again = nb04b.run()                                                      # « Tout exécuter » une deuxième fois
    assert again["result"]["step"] == ns["result"]["step"] and again["trainer"].resumed


def test_04b_trial_is_the_default(nb04b):
    with pytest.raises(Exception, match="ESSAI TERMINÉ") as e:
        nb04b.run(etape="essai", budget=1.0)
    assert type(e.value).__name__ == "EssaiTermine"
    ck = nb04b.drive.root / "checkpoints" / "stt_scratch_v2"
    assert sorted(p.name for p in ck.iterdir()) == ["m0.json", "m0_diagnostic.json", "vitesse.json"]


def test_04b_refuses_another_starting_model(nb04b):
    f = nb04b.drive.root / "models/stt_scratch/model.pt"
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        nb04b.run()
    assert not list((nb04b.drive.root / "checkpoints/stt_scratch_v2").glob("ckpt_*.pt"))


def test_04b_without_common_voice_stops_unless_said_so(nb04b):
    import shutil
    shutil.rmtree(nb04b.drive.root / "data" / "common_voice_fr")
    with pytest.raises(AssertionError, match="03b"):
        nb04b.run()
    ns = nb04b.run(extra=[("AVEC_CV = True ", "AVEC_CV = False ")])
    assert "cv_dev" not in ns["val"] and ns["result"]["raison"] == "termine"


def test_04b_refuses_a_bench_voice_in_the_domain_corpus(nb04b):
    write_csv(nb04b.drive.root / "data/domaine/manifest.csv",
              [{"fichier": "d0.wav", "texte": "bonjour", "locuteur": "L01", "jeu": "train"}])
    with pytest.raises(ValueError, match="banc"):
        nb04b.run(stop=5)


def test_04b_cut_then_resume_never_restarts_from_the_old_model(nb04b):
    def cut(src):
        return src.replace("with clock:\n    result", "import voice_secretary.training.stt_train as ST\n"
                           "real = ST.Trainer.train_step\ncount = []\n"
                           "def step(self, ex, lr):\n    count.append(1)\n"
                           "    if len(count) > 5: raise KeyboardInterrupt\n    return real(self, ex, lr)\n"
                           "ST.Trainer.train_step = step\ntrainer.cfg.save_every_steps = 2\nwith clock:\n    result")
    with pytest.raises(KeyboardInterrupt):
        nb04b.run(edit=cut)
    ns = nb04b.run()
    ck = nb04b.drive.root / "checkpoints" / "stt_scratch_v2"
    assert ns["trainer"].resumed and ns["result"]["raison"] == "termine"
    assert [e["event"] for e in journal(ck)].count("depart") == 1


# ====================================================================== Kaggle : variante du 04b et transfert
def nb_cells(name, repl, before=()):
    """Cellules de code ; `before` s'applique d'abord, puis les commandes « ! » (même indentées) deviennent `pass`."""
    out = []
    for c in json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        for a, b in before:
            src = src.replace(a, b)
        src = "".join(x[:len(x) - len(x.lstrip())] + "pass\n" if x.lstrip().startswith("!") else x
                      for x in src.splitlines(keepends=True))
        for a, b in repl:
            src = src.replace(a, b)
        out.append(src)
    return out


def snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.fixture
def nb04k_kaggle(colab, drive, tmp_path):
    local, vs, working = tmp_path / "work", tmp_path / "vs", tmp_path / "working"
    sha = export_v1(drive.root)
    add_cv(drive.root, tmp_path)
    add_domain(drive.root, DOMAIN)
    (drive.root / "checkpoints").mkdir()
    (drive.root / "checkpoints" / "gpu_stt_v2.json").write_text(
        json.dumps({"secondes": 144.0, "ouvert": False, "plafond_h": 1.0}), encoding="utf-8")
    cells = nb_cells("04b_stt_scratch_v2_kaggle.ipynb",
                     [("/kaggle/input", (tmp_path / "MyDrive").as_posix()), ("/kaggle/working", working.as_posix()),
                      ("/tmp/work", local.as_posix()), ("/tmp/vs", vs.as_posix())])
    base = [("assert DEVICE ==", "assert True or DEVICE =="), ("STTConfig()", TINY),
            ("v = D.load_validation()", "v = {'mls_dev': ['dev_0', 'dev_1', 'dev_2'], 'fleurs_validation': 5}\n"
             "D.COUNTS = {'train': 5, 'validation': 5, 'test': 5}"),
            ("M0_MAX_WER = 0.3", "M0_MAX_WER = 99"), ("max_epochs=300", "max_epochs=2"),
            ("batch_seconds=160, max_epochs=20", "batch_seconds=8, max_epochs=4"),
            ("62f8c94de45ab4014c8396c7f05b5f0802daed9cac0340ede9a0a0fef70c0270", sha),
            ("GPU_APPROUVE = False", "GPU_APPROUVE = True"), ("HOURS_BUDGET = None", "HOURS_BUDGET = 10.0"),
            ('ETAPE = "essai"  ', 'ETAPE = "entrainement"  ')]

    def run(**k):
        import shutil
        shutil.rmtree(local, ignore_errors=True)
        return execute(cells, base, **k)
    return types.SimpleNamespace(run=run, source=drive.root, working=working / "VoiceSecretary")


def test_04b_kaggle_trains_into_working_and_never_writes_the_inputs(nb04k_kaggle):
    before = snapshot(nb04k_kaggle.source)
    ns = nb04k_kaggle.run()
    out = nb04k_kaggle.working
    assert ns["result"]["raison"] == "termine"
    assert ns["SELECT_ON"] == ("fleurs_validation", "cv_dev", "domaine")       # mêmes données que sur Colab
    assert snapshot(nb04k_kaggle.source) == before                             # entrées jamais modifiées
    assert (out / "models/stt_scratch_v2/model.pt").exists() and not (out / "models/stt_scratch").exists()
    assert not (out / "data").exists()                                          # données lues sur place, pas copiées
    assert json.loads((out / "checkpoints/gpu_stt_v2.json").read_text(encoding="utf-8"))["secondes"] >= 144.0
    assert journal(out / "checkpoints/stt_scratch_v2")[0]["val_wer_depart"] == 0.62
    again = nb04k_kaggle.run()                                                  # relancé : reprise, pas de redémarrage
    assert again["trainer"].resumed and again["result"]["step"] == ns["result"]["step"]


def test_04b_kaggle_needs_the_dataset(nb04k_kaggle):
    import shutil
    shutil.rmtree(nb04k_kaggle.source / "manifests")
    with pytest.raises(AssertionError, match="Add Input"):
        nb04k_kaggle.run()


def test_04b_kaggle_cells_are_the_colab_cells_with_other_paths():
    colab_nb = [c for c in json.loads((ROOT / "notebooks/04b_stt_scratch_v2.ipynb").read_text("utf-8"))["cells"]]
    kaggle_nb = [c for c in json.loads((ROOT / "notebooks/04b_stt_scratch_v2_kaggle.ipynb").read_text("utf-8"))["cells"]]
    assert len(colab_nb) == len(kaggle_nb)
    for a, b in list(zip(colab_nb, kaggle_nb))[2:]:
        sa, sb = "".join(a["source"]), "".join(b["source"])
        for x, y in (('DRIVE / "data" / ', "DONNEES / "), ('DRIVE / "models" / "stt_scratch"', 'SOURCE / "models" / "stt_scratch"'),
                     ("/content/vs", "/tmp/vs"), ("Exécution > Modifier le type d'exécution", "Settings > Accelerator > GPU T4")):
            sa = sa.replace(x, y)
        assert sa == sb


@pytest.fixture
def transfert(colab, drive, tmp_path, monkeypatch):
    import builtins, getpass
    local, working = tmp_path / "work", tmp_path / "kaggle_out"
    sha = export_v1(drive.root)
    add_cv(drive.root, tmp_path)
    add_domain(drive.root, DOMAIN)
    (drive.root / "checkpoints/stt_scratch").mkdir(parents=True)
    (drive.root / "checkpoints/stt_scratch/ckpt_v1.pt").write_bytes(b"v1")      # checkpoints du premier modèle
    (drive.root / "checkpoints/stt_scratch_v2").mkdir()
    (drive.root / "checkpoints/stt_scratch_v2/m0.json").write_text('{"essai": "colab"}', encoding="utf-8")
    monkeypatch.setattr(builtins, "input", lambda prompt: "moi")
    monkeypatch.setattr(getpass, "getpass", lambda prompt: "CLE-KAGGLE-SECRETE")
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    cells = nb_cells("04k_transfert_kaggle.ipynb",
                     [("/content/drive/MyDrive", drive.root.parent.as_posix()), ("/content/work", local.as_posix())],
                     before=[('!kaggle kernels output "{KERNEL}" -p "{SORTIE}"',
                              f'shutil.copytree(Path("{working.as_posix()}"), SORTIE / "VoiceSecretary")')])
    return types.SimpleNamespace(cells=cells, sha=sha, root=drive.root, local=local, working=working)


def test_04k_packs_only_what_04b_needs(transfert):
    execute(transfert.cells, [("ENVOYER = False", "ENVOYER = True"),
                              ("62f8c94de45ab4014c8396c7f05b5f0802daed9cac0340ede9a0a0fef70c0270", transfert.sha)])
    import zipfile
    pack = transfert.local / "kaggle_dataset"
    names = set(zipfile.ZipFile(pack / "VoiceSecretary.zip").namelist())
    assert {"VoiceSecretary/models/stt_scratch/model.pt", "VoiceSecretary/data/common_voice_fr/manifest_parts.json",
            "VoiceSecretary/data/domaine/manifest.csv", "VoiceSecretary/manifests/fleurs/fleurs_fr_fr.csv",
            "VoiceSecretary/data/mls_plan_b/part-00.parquet",
            "VoiceSecretary/checkpoints/stt_scratch_v2/m0.json"} <= names
    assert not any(n.startswith("VoiceSecretary/checkpoints/stt_scratch/") for n in names)
    meta = json.loads((pack / "dataset-metadata.json").read_text(encoding="utf-8"))
    assert meta["id"] == "moi/voicesecretary-stt-v2"
    assert not any(b"CLE-KAGGLE-SECRETE" in p.read_bytes() for p in transfert.local.rglob("*") if p.is_file())


def test_04k_refuses_another_model(transfert):
    with pytest.raises(AssertionError, match="pas le modèle attendu"):
        execute(transfert.cells, [("ENVOYER = False", "ENVOYER = True")])


def test_04k_brings_results_back_and_moves_old_ones_aside(transfert):
    from voice_secretary.training.stt_train import file_sha256
    out = transfert.working
    (out / "models/stt_scratch_v2").mkdir(parents=True)
    (out / "models/stt_scratch_v2/model.pt").write_bytes(b"poids v2")
    (out / "models/stt_scratch_v2/config.json").write_text(
        json.dumps({"model_sha256": file_sha256(out / "models/stt_scratch_v2/model.pt")}), encoding="utf-8")
    (out / "checkpoints/stt_scratch_v2").mkdir(parents=True)
    (out / "checkpoints/stt_scratch_v2/journal_entrainement.jsonl").write_text("{}\n", encoding="utf-8")
    (out / "checkpoints/gpu_stt_v2.json").write_text('{"secondes": 20000}', encoding="utf-8")
    v1 = snapshot(transfert.root / "models/stt_scratch")
    execute(transfert.cells, [("RAPATRIER = False", "RAPATRIER = True"), ('KERNEL = ""', 'KERNEL = "moi/04b-kaggle"')])
    root = transfert.root
    assert (root / "models/stt_scratch_v2/model.pt").read_bytes() == b"poids v2"
    assert (root / "checkpoints/stt_scratch_v2/journal_entrainement.jsonl").exists()
    saved = list((root / "sauvegardes").glob("avant_kaggle_*/checkpoints/stt_scratch_v2/m0.json"))
    assert len(saved) == 1 and json.loads(saved[0].read_text(encoding="utf-8")) == {"essai": "colab"}
    assert snapshot(root / "models/stt_scratch") == v1                      # modèle actuel jamais touché
    assert (root / "checkpoints/stt_scratch/ckpt_v1.pt").read_bytes() == b"v1"


def test_04k_refuses_a_corrupted_v2_model(transfert):
    out = transfert.working
    (out / "models/stt_scratch_v2").mkdir(parents=True)
    (out / "models/stt_scratch_v2/model.pt").write_bytes(b"poids v2")
    (out / "models/stt_scratch_v2/config.json").write_text(json.dumps({"model_sha256": "0" * 64}), encoding="utf-8")
    with pytest.raises(AssertionError, match="corrompu"):
        execute(transfert.cells, [("RAPATRIER = False", "RAPATRIER = True"),
                                  ('KERNEL = ""', 'KERNEL = "moi/04b-kaggle"')])
    assert not (transfert.root / "models/stt_scratch_v2").exists()
