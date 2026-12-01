"""SIWIS : module et VRAIES cellules du notebook 05, sur un ZIP et un serveur HTTP locaux (aucun accès extérieur)."""

import hashlib
import io
import json
import sys
import threading
import types
import zipfile
from collections import namedtuple
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

pq = pytest.importorskip("pyarrow.parquet")
sf = pytest.importorskip("soundfile")
pytest.importorskip("soxr")
from voice_secretary.data_prep import siwis as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
R = S.ROOT
EXPECTED = {("1", "parl"): 25, ("2", "book"): 20, ("2", "siwis"): 5, ("2", "sus"): 5}
PREFIX = {"parl": "Le député", "book": "L’hiver", "siwis": "Bonjour", "sus": "La table"}


def wav(seconds=0.05, sr=44100, ch=1, subtype="PCM_16", amp=0.3):
    n = round(seconds * sr)
    y = amp * np.sin(2 * np.pi * 440 * np.arange(n) / sr)
    b = io.BytesIO()
    sf.write(b, np.stack([y] * ch, 1), sr, format="WAV", subtype=subtype)
    return b.getvalue()


def content():
    """Même arborescence que le vrai ZIP, pièges compris."""
    d = {f"{R}/README.txt": b"x", f"{R}/lists/all_wavs.list": b"neut_parl_s01_0000\n",
         f"{R}/other/all_prompts.txt": b"x"}
    for (part, kind), n in EXPECTED.items():
        for i in range(n):
            s = f"neut_{kind}_s01_{i:04d}"
            d[f"{R}/wavs/part{part}/{s}.wav"] = wav()
            d[f"{R}/text/part{part}/{s}.txt"] = f"« {PREFIX[kind]} numéro {i} »\n".encode()
    d[f"{R}/wavs/part2/neut_book_s01_0000.wav"] = wav(10.001)                 # > 10 s : écarté
    d[f"{R}/wavs/part2/neut_book_s01_0001.wav"] = wav(10.0)                   # exactement 10 s : gardé
    for i in range(3):                                                        # même texte, ponctuation différente
        d[f"{R}/text/part1/neut_parl_s01_{i:04d}.txt"] = ("Même phrase" + "!" * i).encode()
    d[f"{R}/text/part2/neut_sus_s01_0000.txt"] = b"MEME phrase"                # et dans un autre type
    d[f"{R}/wavs/part3/emph_parl_s01_0000.wav"] = wav()
    d[f"{R}/wavs/part4/chap_full.wav"] = wav()
    d[f"{R}/wavs/part5/expr_chap_s01_0001.wav"] = wav()
    d[f"{R}/wavs/part1/neut_chap_s01_0001.wav"] = wav()
    d[f"__MACOSX/{R}/wavs/part1/neut_parl_s01_0000.wav"] = b"x"
    return d


def make_zip(d):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w", zipfile.ZIP_DEFLATED) as z:
        for n, v in d.items():
            z.writestr(n, v)
    return b.getvalue()


@pytest.fixture(scope="module")
def good():
    return make_zip(content())


@pytest.fixture
def server():
    srv = types.SimpleNamespace(data=b"", cut=[], ranges=True, log=[], status=None, bad_range=False, to="/zip", extra={})

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            rng = self.headers.get("Range")
            srv.log.append(rng)
            if self.path == "/redir":                                         # DataShare redirige aussi
                self.send_response(302)
                self.send_header("Location", srv.to)
                self.end_headers()
                return
            start = int(rng[6:-1]) if rng and srv.ranges else 0
            body = srv.data[start:] if not srv.status else b"<h1>Forbidden</h1>"
            self.send_response(srv.status or (206 if start else 200))
            for k, v in srv.extra.items():
                self.send_header(k, v)
            if start:
                a = start - 1 if srv.bad_range else start
                self.send_header("Content-Range", f"bytes {a}-{len(srv.data) - 1}/{len(srv.data)}")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body[:srv.cut.pop(0)] if srv.cut else body)

        def log_message(self, *a):
            pass

    h = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=h.serve_forever, daemon=True).start()
    srv.url = f"http://127.0.0.1:{h.server_port}/redir"
    yield srv
    h.shutdown()
    h.server_close()


def hits(srv):
    return len(srv.log) // 2                                                  # redirection + fichier


@pytest.fixture
def env(tmp_path, server, monkeypatch, good):
    server.data = good
    monkeypatch.setattr(S, "PER_PART", 20)
    monkeypatch.setattr("shutil.disk_usage", lambda p: namedtuple("U", "total used free")(10**11, 0, 10**11))
    e = types.SimpleNamespace(srv=server, out=tmp_path / "out", man=tmp_path / "man", work=tmp_path / "work")

    def run(data=None):
        if data is not None:
            server.data = data
        return S.prepare(e.out, e.man, e.work, url=server.url, size=len(server.data),
                         md5=hashlib.md5(server.data).hexdigest(), expected=EXPECTED, wait=0, log=lambda m: None)
    e.run = run
    return e


# ------------------------------------------------------------------ valeurs relevées
def test_real_constants():
    assert S.ZIP_BYTES == 2_868_830_753 and S.ZIP_MD5 == "4328f1e7b731fc6dd0654947221d1a18"
    assert sum(S.EXPECTED.values()) == 8175 and (S.SRC_SR, S.SR, S.MAX_S, S.SEED, S.HELD_OUT) == (44100, 22050, 10.0, 42, 0.05)


# ------------------------------------------------------------------ chemin nominal
def test_nominal(env):
    s = env.run()
    rows = S.load_index(env.man / "siwis_neut_manifest.csv")
    ids = {r["id"] for r in rows}
    assert s["segments"] == len(ids) == 54 and s["parts"] == 3
    assert "neut_book_s01_0000" not in ids and "neut_book_s01_0001" in ids
    assert not (env.work / "siwis.zip").exists() and not list(env.work.iterdir())
    by = {r["id"]: r for r in rows}
    assert by["neut_book_s01_0002"]["texte"] == "« L’hiver numéro 2 »"
    assert len({by[i]["split"] for i in ("neut_parl_s01_0000", "neut_parl_s01_0001", "neut_parl_s01_0002",
                                         "neut_sus_s01_0000")}) == 1
    for p in env.out.glob("*.parquet"):
        for r in pq.read_table(p).to_pylist():
            y, sr = sf.read(io.BytesIO(r["audio"]))
            assert sr == 22050 and abs(len(y) - by[r["id"]]["echantillons_44k"] / 2) <= 1
            assert r["texte"] == by[r["id"]]["texte"] and 0.25 < abs(y).max() < 0.35
    assert json.loads((env.man / "RESUME.json").read_text(encoding="utf-8")) == s


def test_rerun_downloads_nothing(env):
    env.run()
    n = hits(env.srv)
    env.run()
    assert hits(env.srv) == n


# ------------------------------------------------------------------ téléchargement
def test_network_cut_resumes_at_exact_offset(env):
    env.srv.cut = [1000, 500]
    env.run()
    assert env.srv.log[1::2] == [None, "bytes=1000-", "bytes=1500-"]


def test_server_without_ranges_restarts_from_zero(env):
    env.srv.ranges, env.srv.cut = False, [1000]
    assert env.run()["segments"] == 54 and hits(env.srv) == 2


def test_bad_content_range_refused(env):
    env.srv.cut, env.srv.bad_range = [1000], True
    with pytest.raises(ValueError, match="Reprise incohérente"):
        env.run()


def test_interrupted_zip_is_never_taken_for_complete(env, good):
    env.work.mkdir()
    (env.work / "siwis.zip").write_bytes(good[:500])
    assert env.run()["segments"] == 54


def test_same_size_corrupted_zip_refused_and_deleted(env, good, tmp_path):
    env.srv.data = good[:-1] + bytes([good[-1] ^ 1])
    for existing in (False, True):
        dst = tmp_path / "x.zip"
        if existing:
            dst.write_bytes(env.srv.data)
        with pytest.raises(ValueError, match="MD5"):
            S.download_zip(dst, env.srv.url, len(good), hashlib.md5(good).hexdigest(), wait=0, log=lambda m: None)
        assert not dst.exists() and not list(tmp_path.glob("*.partiel"))


def test_oversized_partial_restarted(tmp_path, env, good):
    (tmp_path / "x.zip.partiel").write_bytes(good + b"x")
    dst = S.download_zip(tmp_path / "x.zip", env.srv.url, len(good), hashlib.md5(good).hexdigest(), wait=0)
    assert dst.read_bytes() == good


def test_wrong_announced_size_stops(env, tmp_path):
    env.srv.data = b"<html>erreur</html>"
    with pytest.raises(ValueError, match="Taille annoncée"):
        S.download_zip(tmp_path / "x.zip", env.srv.url, 999, "0", wait=0)


def test_unexpected_status_stops(env, tmp_path):
    env.srv.status = 203
    with pytest.raises(ValueError, match="HTTP"):
        S.download_zip(tmp_path / "x.zip", env.srv.url, len(env.srv.data), "0", wait=0)


@pytest.mark.parametrize("code", [400, 401, 403, 404, 410, 429, 451])
@pytest.mark.parametrize("partial", [False, True])
def test_refusal_stops_after_one_request(env, code, partial, good):
    env.srv.status = code
    env.srv.extra = {"Retry-After": "77", "Set-Cookie": "jeton=secret"}
    env.work.mkdir()
    if partial:
        (env.work / "siwis.zip.partiel").write_bytes(good[:100])
    logs = []
    with pytest.raises(S.AccessRefused, match=f"HTTP {code}") as e:
        S.prepare(env.out, env.man, env.work, url=env.srv.url, size=len(good), expected=EXPECTED, wait=0,
                  log=logs.append)
    msg = str(e.value)
    assert hits(env.srv) == 1 and not logs
    assert "/zip" in msg and "77" in msg and "Forbidden" in msg and "secret" not in msg
    assert partial == (env.work / "siwis.zip.partiel").exists()                # rien de déjà reçu n'est perdu
    assert not list(env.out.iterdir())


@pytest.mark.parametrize("code", [408, 500, 503])
def test_temporary_errors_are_retried_but_not_forever(env, code):
    env.srv.status = code
    with pytest.raises(OSError, match="5 tentatives sans aucun progrès"):
        env.run()
    assert hits(env.srv) == 5


def test_slow_progress_is_not_a_stall(env):
    env.srv.cut = [10] * 8
    assert env.run()["segments"] == 54 and hits(env.srv) == 9


def test_stall_counter_is_reset_by_progress(env):
    env.srv.cut = [0, 0, 0, 10, 0, 0, 0, 10, 0, 0]
    assert env.run()["segments"] == 54


@pytest.mark.parametrize("to", ["http://localhost:9/zip", "https://exemple.invalid/zip"])
def test_redirect_to_another_server_refused(env, to):
    env.srv.to = to
    with pytest.raises(S.AccessRefused, match="autre serveur"):
        env.run()
    assert len(env.srv.log) == 1


# ------------------------------------------------------------------ ZIP officiel déposé à la main
def deposit_run(env, good, data):
    dep = env.work.parent / "depot.zip"
    dep.write_bytes(data)
    env.srv.status = 403                                                       # DataShare refuse Colab
    return dep, lambda: S.prepare(env.out, env.man, env.work, url=env.srv.url, size=len(good), expected=EXPECTED,
                                  md5=hashlib.md5(good).hexdigest(), deposit=dep, wait=0, log=lambda m: None)


def test_deposit_used_without_network_and_kept(env, good):
    dep, run = deposit_run(env, good, good)
    s = run()
    assert s["segments"] == 54 and not env.srv.log
    assert dep.read_bytes() == good and not list(env.work.iterdir())
    dep.unlink()
    assert run() == s and not env.srv.log                                      # terminé : dépôt devenu inutile


@pytest.mark.parametrize("bad,msg", [(lambda g: g[:-5], "envoi incomplet"),
                                     (lambda g: g[:-1] + bytes([g[-1] ^ 1]), "MD5")])
@pytest.mark.parametrize("old_local", [False, True])
def test_bad_deposit_refused_and_kept(env, good, bad, msg, old_local):
    dep, run = deposit_run(env, good, bad(good))
    env.work.mkdir()
    if old_local:
        (env.work / "siwis.zip").write_bytes(bad(good))
    with pytest.raises(ValueError, match=msg):
        run()
    assert dep.read_bytes() == bad(good) and not env.srv.log and not list(env.out.iterdir())
    assert not (env.work / "siwis.zip.depot").exists()


def test_verified_local_zip_not_copied_again(env, good, monkeypatch):
    dep, run = deposit_run(env, good, good)
    env.work.mkdir()
    (env.work / "siwis.zip").write_bytes(good)
    real = S.shutil.copyfile
    monkeypatch.setattr("shutil.copyfile", lambda a, b: pytest.fail("copie inutile") if a == dep else real(a, b))
    assert run()["segments"] == 54


def test_dead_server_gives_up(tmp_path):
    with pytest.raises(OSError, match="incomplet"):
        S.download_zip(tmp_path / "x.zip", "http://127.0.0.1:9/zip", 10, "0", attempts=2, wait=0, log=lambda m: None)


# ------------------------------------------------------------------ contenu inattendu
BAD_WAV = f"{R}/wavs/part1/neut_parl_s01_0007.wav"
BAD_TXT = f"{R}/text/part1/neut_parl_s01_0007.txt"


@pytest.mark.parametrize("name,value,msg", [
    (BAD_WAV, wav(sr=22050), "format"), (BAD_WAV, wav(ch=2), "format"), (BAD_WAV, wav(subtype="PCM_24"), "format"),
    (BAD_WAV, wav(amp=0), "silence"), (BAD_WAV, wav(seconds=0), "vide"),
    (BAD_WAV, None, "Inventaire"), (BAD_TXT, None, "textes absents"),
    (BAD_TXT, b" \n", "texte vide"), (BAD_TXT, "« ... »".encode(), "texte vide"),
    (BAD_TXT, "été".encode("latin-1"), "utf-8"), (BAD_TXT, "a�".encode(), "illisible"),
    (f"{R}/wavs/part1/neut_parl_s01_9999.wav", wav(), "Inventaire"),
    (f"{R}/wavs/part3/neut_parl_s02_0001.wav", wav(), "Inventaire"),
])
def test_anomaly_stops_and_publishes_no_audio(env, name, value, msg):
    d = content()
    d[name] = value
    if value is None:
        del d[name]
    with pytest.raises(ValueError, match=msg):
        env.run(make_zip(d))
    assert not list(env.out.iterdir()) and (env.work / "siwis.zip").exists()
    assert not (env.man / "siwis_neut_manifest.csv").exists()


def test_text_in_wrong_part_is_not_used(env):
    d = content()
    d[f"{R}/text/part2/neut_parl_s01_0007.txt"] = d.pop(BAD_TXT)
    with pytest.raises(ValueError, match="textes absents"):
        env.run(make_zip(d))


def test_crc_error_stops(env, good):
    with zipfile.ZipFile(io.BytesIO(good)) as z:
        off = z.getinfo(BAD_WAV).header_offset + 30 + len(BAD_WAV) + 20
    bad = bytearray(good)
    bad[off] ^= 0xFF
    with pytest.raises(Exception, match="(?i)crc|decompress"):
        env.run(bytes(bad))
    assert not list(env.out.iterdir())


# ------------------------------------------------------------------ reprise
class Drop(Exception):
    pass


def test_session_lost_between_parts(env, monkeypatch):
    real, calls = S.to_flac, []

    def drop(y):
        calls.append(1)
        if len(calls) == 25:
            raise Drop
        return real(y)
    monkeypatch.setattr(S, "to_flac", drop)
    with pytest.raises(Drop):
        env.run()
    assert len(list(env.out.glob("*.parquet"))) == 1 and (env.work / "siwis.zip").exists()
    import shutil
    shutil.rmtree(env.work)                                                   # nouvelle session Colab
    calls.clear()
    monkeypatch.setattr(S, "to_flac", lambda y: calls.append(1) or real(y))
    assert env.run()["segments"] == 54 and len(calls) == 34


@pytest.mark.parametrize("damage", ["part", "receipt", "missing", "foreign_index"])
def test_damaged_part_is_rebuilt(env, damage, monkeypatch):
    s = env.run()
    p = sorted(env.out.glob("*.parquet"))[1]
    rec = env.man / "parts" / f"{p.name}.json"
    if damage == "part":
        b = bytearray(p.read_bytes())
        b[len(b) // 2] ^= 1
        p.write_bytes(bytes(b))
    elif damage == "receipt":
        rec.write_text("[]", encoding="utf-8")
    elif damage == "missing":
        p.unlink()
    else:
        j = json.loads(rec.read_text(encoding="utf-8"))
        rec.write_text(json.dumps({**j, "lignes_sha256": "autre"}), encoding="utf-8")
    n, done = hits(env.srv), []
    real = S.to_flac
    monkeypatch.setattr(S, "to_flac", lambda y: done.append(1) or real(y))
    assert env.run() == s and hits(env.srv) == n + 1 and len(done) == 20


def test_damaged_index_is_rebuilt_identically(env):
    env.run()
    idx = env.man / "siwis_neut_manifest.csv"
    ref = idx.read_bytes()
    idx.write_bytes(ref[:-40])
    env.run()
    assert idx.read_bytes() == ref


def test_interrupted_copy_leaves_no_final_file(env, monkeypatch):
    import shutil
    real = shutil.copyfile

    def cut(src, dst):
        if str(dst).endswith(".parquet.tmp"):
            Path(dst).write_bytes(b"x")
            raise Drop
        return real(src, dst)
    monkeypatch.setattr("shutil.copyfile", cut)
    with pytest.raises(Drop):
        env.run()
    assert not list(env.out.glob("*.parquet"))
    monkeypatch.setattr("shutil.copyfile", real)
    assert env.run()["segments"] == 54 and not list(env.out.glob("*.tmp"))


def test_zip_kept_when_final_check_fails(env):
    env.out.mkdir()
    (env.out / "intrus.parquet").write_bytes(b"x")
    with pytest.raises(ValueError, match="inattendus"):
        env.run()
    assert (env.work / "siwis.zip").exists() and not (env.man / "RESUME.json").exists()
    assert (env.out / "intrus.parquet").exists()                              # jamais supprimé d'office


@pytest.mark.parametrize("edit,msg", [
    (lambda g: g.update(texte="autre"), "contenu"), (lambda g: g.update(split="x"), "contenu"),
    (lambda g: g.update(audio=wav(0.05, sr=22050)), "FLAC inattendu"),                 # bonne durée, pas un FLAC
    (lambda g: g.update(audio=S.to_flac(np.zeros(4410, dtype="float32"))), "FLAC inattendu")])
def test_final_check_reads_the_content(env, edit, msg):
    env.run()
    import pyarrow as pa
    p = sorted(env.out.glob("*.parquet"))[0]
    rows = pq.read_table(p).to_pylist()
    edit(rows[7])
    pq.write_table(pa.Table.from_pylist(rows), p)
    rec = env.man / "parts" / f"{p.name}.json"
    j = json.loads(rec.read_text(encoding="utf-8"))
    rec.write_text(json.dumps({**j, "octets": p.stat().st_size, "sha256": S.sha256(p)}), encoding="utf-8")
    with pytest.raises(ValueError, match=msg):
        S.final_check(S.load_index(env.man / "siwis_neut_manifest.csv"), env.out, env.man / "parts")


def test_low_space_stops_before_download(env, monkeypatch):
    for where, free in ((env.out, 1.4e9), (env.work, 4.9e9)):                 # l'autre disque est vide
        monkeypatch.setattr("shutil.disk_usage", lambda p: namedtuple("U", "total used free")(
            0, 0, free if p == where else 1e11))
        with pytest.raises(OSError, match="Espace insuffisant"):
            env.run()
    assert not env.srv.log


# ------------------------------------------------------------------ découpage
def rows_(n):
    return [{"id": f"{i:05d}", "type": "parl" if i % 3 else "book", "texte": f"phrase {i % (n - 50)}"} for i in range(n)]


def test_split_is_reproducible_stratified_and_leak_free():
    a, b = rows_(2000), rows_(2000)[::-1]
    S.assign_splits(a)
    S.assign_splits(b)
    sa = {r["id"]: r["split"] for r in a}
    assert sa == {r["id"]: r["split"] for r in b}
    seen = {}
    for r in a:
        assert seen.setdefault(S.text_key(r["texte"]), r["split"]) == r["split"]
    for kind in ("parl", "book"):
        g = [r["split"] for r in a if r["type"] == kind]
        for s in ("dev", "test"):
            assert 0.043 < g.count(s) / len(g) < 0.06
    for d in ([0, 1], [1, 0]):                                                # texte commun à deux types
        rows = [{"id": f"{i}", "type": ("parl", "book")[i], "texte": "x"} for i in d] + rows_(60)
        S.assign_splits(rows)
        d[:] = [r["split"] for r in sorted(rows, key=lambda r: r["id"])]
        seen.setdefault("ordre", d)
        assert d == seen["ordre"]
    c = rows_(2000)
    S.assign_splits(c, seed=7)
    assert {r["id"]: r["split"] for r in c} != sa


# ------------------------------------------------------------------ vraies cellules du notebook
@pytest.fixture
def nb(tmp_path, server, monkeypatch, good):
    server.data = good
    drive, local, vs = tmp_path / "MyDrive", tmp_path / "work", tmp_path / "vs"
    (drive / "VoiceSecretary" / "manifests").mkdir(parents=True)
    monkeypatch.setattr("shutil.disk_usage", lambda p: namedtuple("U", "total used free")(10**11, 0, 10**11))
    monkeypatch.setattr(sys, "path", sys.path[:])
    played = []
    for name, attrs in (("google", {}), ("google.colab", {"drive": types.SimpleNamespace(mount=lambda p: None)}),
                        ("IPython", {}), ("IPython.display", {"Audio": lambda data: data, "display": played.append})):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
    # Les modules doivent venir de la cellule du notebook, pas de src/
    for k in [k for k in sys.modules if k.startswith("voice_secretary")]:
        monkeypatch.delitem(sys.modules, k)
    cells = []
    for c in json.loads((ROOT / "notebooks" / "05_tts_data_prep.ipynb").read_text(encoding="utf-8"))["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(x for x in c["source"] if not x.startswith("!"))
        for a, b in (("/content/drive/MyDrive", drive.as_posix()), ("/content/work", local.as_posix()),
                     ("/content/vs", vs.as_posix())):
            src = src.replace(a, b)
        cells.append(src)

    def run(before=None):
        ns = {}
        for src in cells:
            if "siwis.prepare(" in src:
                src = src.replace("deposit=DEPOT)", "deposit=DEPOT, **KW)")
                assert "**KW" in src
                ns["KW"] = dict(url=server.url, size=len(good), md5=hashlib.md5(good).hexdigest(),
                                expected=EXPECTED, wait=0)
                if before:
                    before(ns)
            exec(compile(src, "notebook05", "exec"), ns)
        return ns
    yield types.SimpleNamespace(run=run, played=played, drive=drive / "VoiceSecretary", vs=vs, srv=server, local=local)
    for k in [k for k in sys.modules if k.startswith("voice_secretary")]:
        del sys.modules[k]


def test_notebook_cells_run_and_rerun(nb):
    ns = nb.run()
    assert Path(ns["siwis"].__file__).is_relative_to(nb.vs)
    assert ns["summary"]["segments"] == 54 and nb.played and nb.played[0][:4] == b"fLaC"
    assert (nb.drive / "manifests" / "siwis" / "siwis_neut_manifest.csv").exists()
    assert len(list((nb.drive / "data" / "siwis_neut_22k").glob("*.parquet"))) == 1
    assert not (nb.local / "siwis" / "siwis.zip").exists()
    n = hits(nb.srv)
    nb.run()
    assert hits(nb.srv) == n


def test_notebook_stops_at_once_on_403_then_accepts_the_deposit(nb, good):
    nb.srv.status = 403
    with pytest.raises(Exception, match="HTTP 403 .* aucune relance"):
        nb.run()
    assert hits(nb.srv) == 1
    dep = nb.drive / "depot" / "SiwisFrenchSpeechSynthesisDatabase.zip"
    dep.parent.mkdir()
    dep.write_bytes(good)
    assert nb.run()["summary"]["segments"] == 54
    assert hits(nb.srv) == 1 and dep.exists()


def test_notebook_stops_over_drive_budget(nb):
    with pytest.raises(AssertionError, match="Budget Drive"):
        nb.run(lambda ns: ns.update(drive_usage_gb=lambda: 9.5))
    assert not nb.srv.log
