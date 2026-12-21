"""EXÉCUTE les vraies cellules du notebook 03 sur un Drive et un Hugging Face simulés (aucun accès réseau).

Ce test aurait détecté l'erreur d'origine : les lignes simulées sont mélangées et les locuteurs dispersés
dans les 34 fichiers, comme dans les données réelles.
"""

import io
import json
import random
import sys
import types
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPO, REV = "facebook/multilingual_librispeech", "2e83e61823b4c47dcbcb1980bb88601274127609"
N_FILES, BOOKS, PER_BOOK = 34, ("7", "9"), 60


class Drop(Exception):
    """Coupure de la session Colab."""


@pytest.fixture
def world(tmp_path, monkeypatch):
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.zeros(160, dtype=np.float32), 16000, format="WAV")
    wav = buf.getvalue()                                       # 0,01 s
    speakers = ["14", "140", "12709", "9"]
    rows = [{"id": f"{s}_{b}_{i:06d}", "speaker_id": s, "chapter_id": b, "audio_duration": 0.01,
             "transcript": "bonjour", "audio": {"bytes": wav, "path": "x.opus"}}
            for s in speakers for b in (*BOOKS, "99") for i in range(PER_BOOK)]       # livre 99 : hors plan
    random.Random(1).shuffle(rows)
    files = {}
    for n in range(N_FILES):
        files[f"french/train-{n:05d}-of-00034.parquet"] = pa.Table.from_pylist(rows[n::N_FILES])
    for split, n in (("dev", 2416), ("test", 2426)):
        files[f"french/{split}-00000-of-00001.parquet"] = pa.Table.from_pylist(
            [{**rows[0], "id": f"{split}_{i}"} for i in range(n)])
    blobs = {}
    for name, table in files.items():
        b = io.BytesIO()
        pq.write_table(table, b)
        blobs[name] = b.getvalue()

    drive_root, local, modules = tmp_path / "MyDrive", tmp_path / "work", tmp_path / "vs"
    plan_dir = drive_root / "VoiceSecretary" / "manifests" / "mls_plan_b"
    plan_dir.mkdir(parents=True)
    cap_min = 0.01                                             # 0,6 s = 60 segments de 0,01 s
    (plan_dir / "selection_config.json").write_text(json.dumps({
        "revision": REV, "depot": REPO, "seed": 42, "plafond_minutes_par_locuteur": cap_min,
        "unites_retenues": 8}), encoding="utf-8")
    (plan_dir / "chapitres_retenus.csv").write_text(
        "speaker_id,chapter_id,gender,minutes,chapitres,ordre_tirage,unite_de_bord,title\n" + "".join(
            f"{s},{b},F,1,1,{k},False,t\n" for s in speakers for k, b in enumerate(BOOKS)), encoding="utf-8")

    w = types.SimpleNamespace(downloads=[], remote=[], fleurs_loads=0, drop_on=None, remote_ok=True, blobs=blobs,
                              drive=drive_root / "VoiceSecretary", local=local, plan_dir=plan_dir,
                              total=len(rows), speakers=speakers)

    def hf_hub_download(repo, name, repo_type, revision, local_dir):
        assert (repo, repo_type, revision) == (REPO, "dataset", REV)
        if name == w.drop_on:
            raise Drop(name)
        w.downloads.append(name)
        p = Path(local_dir) / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(blobs[name])
        return str(p)

    class FS:
        def open(self, path, mode, block_size):
            name = path.removeprefix(f"datasets/{REPO}@{REV}/")
            if not w.remote_ok:
                raise ConnectionError("lecture par plages refusée")
            w.remote.append(name)
            return io.BytesIO(blobs[name])

    class Split(list):
        def remove_columns(self, cols):
            return [{k: v for k, v in r.items() if k not in cols} for r in self]

    def load_dataset(repo, config, revision, cache_dir):
        w.fleurs_loads += 1
        Path(cache_dir).mkdir(parents=True)
        (Path(cache_dir) / "gros.arrow").write_bytes(b"x")
        ex = {"id": 1, "num_samples": 16000, "gender": 0, "transcription": "a", "raw_transcription": "A", "audio": b""}
        return {"train": Split([ex] * 3193), "validation": Split([ex] * 289), "test": Split([ex] * 676)}

    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    module("google", colab=module("google.colab", drive=types.SimpleNamespace(mount=lambda p: None)))
    module("huggingface_hub", hf_hub_download=hf_hub_download, HfFileSystem=FS,
           list_repo_files=lambda *a, **k: list(blobs))
    module("datasets", load_dataset=load_dataset)
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "0")
    monkeypatch.setattr(sys, "path", sys.path[:])
    monkeypatch.setattr("shutil.disk_usage", lambda p: namedtuple("U", "total used free")(10**11, 0, 10**11))

    nb = json.loads((ROOT / "notebooks" / "03_stt_data_prep.ipynb").read_text(encoding="utf-8"))
    cells = []
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            src = "".join(x for x in c["source"] if not x.startswith("!"))
            for old, new in (("/content/drive/MyDrive", drive_root.as_posix()), ("/content/work", local.as_posix()),
                             ("/content/vs", modules.as_posix())):
                src = src.replace(old, new)
            cells.append(src.replace("EXPECTED_ROWS = 258213", f"EXPECTED_ROWS = {len(rows)}")
                         .replace("MIN_HOURS, MAX_HOURS = 30, 50", "MIN_HOURS, MAX_HOURS = 0, 1"))

    def run():
        import shutil
        shutil.rmtree(local, ignore_errors=True)               # nouvelle session : disque Colab vide
        ns = {}
        for src in cells:
            exec(compile(src, "notebook03", "exec"), ns)
        return ns

    w.run = run
    yield w
    for k in [k for k in sys.modules if k.startswith("voice_secretary")]:   # copie du notebook (sans stt) :
        del sys.modules[k]                                                  # ne pas la laisser aux tests suivants


def check_result(w):
    out = w.drive / "data" / "mls_plan_b"
    got = [r for p in sorted(out.glob("part-*.parquet")) for r in pq.read_table(p).to_pylist()]
    assert len({r["id"] for r in got}) == len(got)
    for s in w.speakers:
        mine = [r for r in got if r["speaker_id"] == s]
        assert 55 <= len(mine) <= 60 and {r["chapter_id"] for r in mine} == {"7"}     # plafond atteint dès le 1er livre
    for f in ("segments_selectionnes.csv", "totaux_par_locuteur.csv", "shards.csv", "RESUME.md",
              "dev_manifest.csv", "test_manifest.csv"):
        assert (w.plan_dir / f).exists(), f
    assert (w.drive / "manifests" / "fleurs" / "fleurs_fr_fr.csv").exists()
    assert not (w.local / "fleurs").exists()
    assert not [p for p in w.local.rglob("*") if p.is_file()]                          # rien ne reste sur Colab
    assert not list(w.drive.rglob("*.tmp"))


def test_full_run_on_unsorted_data(world):
    world.run()
    check_result(world)
    train = [n for n in world.downloads if "train-" in n]
    assert len(train) == len(set(train)) == N_FILES and len(world.remote) == N_FILES


def test_full_run_when_remote_reading_is_refused(world):
    world.remote_ok = False
    world.run()
    check_result(world)
    assert len([n for n in world.downloads if "train-" in n]) == 2 * N_FILES           # ≈ 34 Go annoncés


def test_dropped_session_resumes(world):
    world.drop_on = "french/train-00010-of-00034.parquet"
    with pytest.raises(Drop):
        world.run()
    assert len(world.downloads) == 10
    world.drop_on, world.downloads[:], world.remote[:] = None, [], []
    world.run()
    check_result(world)
    train = [n for n in world.downloads if "train-" in n]
    assert len(train) == 24 and "french/train-00009-of-00034.parquet" not in train
    assert world.remote == [] and world.fleurs_loads == 1


def test_second_run_downloads_nothing(world):
    world.run()
    world.downloads.clear()
    world.run()
    check_result(world)
    assert world.downloads == []


def test_row_count_mismatch_stops_before_extraction(world):
    name = "french/train-00033-of-00034.parquet"            # une seule ligne manque, le reste est cohérent
    table = pq.read_table(io.BytesIO(world.blobs[name]))
    b = io.BytesIO()
    pq.write_table(table.slice(0, table.num_rows - 1), b)
    world.blobs[name] = b.getvalue()
    with pytest.raises(AssertionError, match="lignes au lieu de"):
        world.run()
    assert world.downloads == []


def test_low_drive_space_stops_first(world, monkeypatch):
    free = lambda p: 10**9 if "VoiceSecretary" in str(p) else 10**11      # seul Drive est presque plein
    monkeypatch.setattr("shutil.disk_usage", lambda p: namedtuple("U", "total used free")(0, 0, free(p)))
    with pytest.raises(AssertionError, match="sur Drive"):
        world.run()
    assert world.downloads == [] and world.fleurs_loads == 0
