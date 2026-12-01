"""Plan B MLS : sélection et extraction sur de VRAIS fichiers Parquet, non triés, locuteurs dispersés, coupures."""

import io
import json
import random
import shutil
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

from voice_secretary.data_prep import mls_extract as mx  # noqa: E402
from voice_secretary.data_prep.mls_selection import missing_units, select_segments  # noqa: E402

# Identifiants RÉELS relevés le 01/12/2026 (API rows, train), dans leur ordre réel : ni triés, ni groupés.
REAL_ORDER = ["10065_10039_000000", "10065_10039_000019", "1840_10379_001511", "12541_10527_000147",
              "6249_11031_001907", "12709_13640_001923", "1474_2105_000695", "123_2876_000198", "123_486_000273",
              "3698_6441_002360", "9804_9061_001222", "12899_9961_000099", "12709_9961_000007"]


def row(seg_id, dur=10.0):
    spk, chap, _ = seg_id.split("_")
    return {"id": seg_id, "speaker_id": spk, "chapter_id": chap, "audio_duration": dur}


def test_real_order_is_neither_sorted_nor_grouped():
    assert REAL_ORDER != sorted(REAL_ORDER)
    speakers = [i.split("_")[0] for i in REAL_ORDER]
    runs = [s for n, s in enumerate(speakers) if n == 0 or speakers[n - 1] != s]
    assert len(runs) > len(set(speakers))


def test_cap_counts_distant_appearances_of_a_speaker():
    rows = [row(i) for i in REAL_ORDER]
    rank = {(r["speaker_id"], r["chapter_id"]): 0 for r in rows} | {("12709", "9961"): 1}
    assert len(select_segments(rows, rank, 1000)) == len(rows)
    kept = [r["id"] for r in select_segments(rows, rank, 10) if r["speaker_id"] == "12709"]
    assert kept == ["12709_13640_001923"]


def test_rank_order_and_stop_at_first_overflow():
    rows = [row("1_4_000001", 2), row("1_5_000001", 15), row("1_9_000000"), row("1_4_000000", 11), row("1_5_000000", 15)]
    kept = select_segments(rows, {("1", "5"): 0, ("1", "4"): 1}, 40)
    assert [r["id"] for r in kept] == ["1_5_000000", "1_5_000001"]   # 11 s dépasse : les 2 s suivantes aussi exclues


def test_numeric_segment_order():
    rows = [row("1_1_1000000"), row("1_1_999999")]
    assert [r["id"] for r in select_segments(rows, {("1", "1"): 0}, 10)] == ["1_1_999999"]


@pytest.mark.parametrize("seed", range(20))
def test_result_independent_of_row_order(seed):
    rows = [row(f"{s}_{c}_{i:06d}", 10 + (s * i) % 10) for s in (1, 14, 140) for c in (3, 7) for i in range(12)]
    rank = {(str(s), str(c)): int(c == 3) for s in (1, 14, 140) for c in (3, 7)}
    expected = select_segments(rows, rank, 95)
    shuffled = rows[:]
    random.Random(seed).shuffle(shuffled)
    assert select_segments(shuffled, rank, 95) == expected
    for s in ("1", "14", "140"):
        assert 0 < sum(r["audio_duration"] for r in expected if r["speaker_id"] == s) <= 95


@pytest.mark.parametrize("bad", [
    [row("1_1_000000"), row("1_1_000000")],
    [{**row("1_1_000000"), "speaker_id": "2"}],
    [row("1_1_000000", 0.0)], [row("1_1_000000", float("nan"))], [row("1_1_000000", None)],
])
def test_inconsistent_index_rejected(bad):
    with pytest.raises(ValueError):
        select_segments(bad, {("1", "1"): 0}, 100)


def test_missing_units_reported():
    assert missing_units([row("1_1_000000")], {("1", "1"): 0, ("2", "7"): 0}) == [("2", "7")]


# ---------------------------------------------------------------- vrais fichiers Parquet
class Hub:
    """Dépôt simulé : fichiers Parquet locaux, compte les téléchargements, peut couper la session."""

    def __init__(self, folder, shards):
        self.folder, self.calls, self.fail_on, self.names = folder, [], None, list(shards)
        for name, ids in shards.items():
            rows = [{**row(i), "transcript": f"texte {i}", "file": "x.opus",
                     "audio": {"bytes": f"OPUS-{i}".encode() * 50, "path": f"{i}.opus"}} for i in ids]
            pq.write_table(pa.Table.from_pylist(rows), folder / name, row_group_size=2)

    def download(self, name, dest):
        self.calls.append(name)
        target = dest / "sous" / name
        target.parent.mkdir(parents=True)
        shutil.copy(self.folder / name, target)
        (dest / "cache_annexe.bin").write_bytes(b"x" * 1000)     # caches de la bibliothèque : à supprimer aussi
        if name == self.fail_on:
            raise ConnectionError("session coupée")
        return target

    def open_remote(self, name):
        return open(self.folder / name, "rb")


@pytest.fixture
def env(tmp_path):
    (tmp_path / "hub").mkdir()
    shards = {"s0": REAL_ORDER[:5], "s1": REAL_ORDER[5:9], "s2": REAL_ORDER[9:]}
    return Hub(tmp_path / "hub", shards), tmp_path / "work", tmp_path / "drive"


def index_all(hub, work, drive, remote=True):
    paths = [drive / "index" / f"{n}.parquet" for n in hub.names]
    for n, p in zip(hub.names, paths):
        mx.index_shard(n, p, work, hub.open_remote if remote else None, hub.download, log=lambda m: None)
    return mx.load_index(hub.names, paths)


def extract_all(hub, work, drive, kept):
    return [mx.extract_shard(n, [r for r in kept if r["shard"] == n], drive / f"part-{n}.parquet",
                             drive / "recus" / f"{n}.json", work, hub.download) for n in hub.names]


def selection(rows):
    rank = {(r["speaker_id"], r["chapter_id"]): 0 for r in rows if r["speaker_id"] != "123"}
    return select_segments(rows, rank, 1000)


@pytest.mark.parametrize("remote", [True, False])
def test_end_to_end_keeps_exact_audio_and_leaves_nothing(env, remote):
    hub, work, drive = env
    rows = index_all(hub, work, drive, remote)
    assert hub.calls == ([] if remote else hub.names)
    kept = selection(rows)
    extract_all(hub, work, drive, kept)
    out = [r for n in hub.names for r in pq.read_table(drive / f"part-{n}.parquet").to_pylist()]
    assert {r["id"] for r in out} == {r["id"] for r in kept} == {i for i in REAL_ORDER if not i.startswith("123_")}
    for r in out:
        assert r["audio"]["bytes"] == f"OPUS-{r['id']}".encode() * 50 and r["transcript"] == f"texte {r['id']}"
    assert list(work.iterdir()) == []


def test_remote_index_does_not_read_audio(tmp_path):
    rows = [{**row(f"1_1_{i:06d}"), "transcript": "t",
             "audio": {"bytes": random.Random(i).randbytes(20_000), "path": "p"}} for i in range(200)]
    path = tmp_path / "gros.parquet"
    pq.write_table(pa.Table.from_pylist(rows), path, compression="none")
    read = []

    class Counting(io.FileIO):
        def read(self, size=-1):
            b = super().read(size)
            read.append(len(b))
            return b

    mx.index_shard("gros", tmp_path / "i.parquet", tmp_path / "w", lambda _: Counting(path, "rb"), None)
    assert pq.read_table(tmp_path / "i.parquet").num_rows == 200
    assert 0 < sum(read) < path.stat().st_size * 0.1


def test_remote_failure_falls_back_to_download(env):
    hub, work, drive = env

    def broken(name):
        raise ConnectionError("429")

    logs = []
    mx.index_shard("s0", drive / "i.parquet", work, broken, hub.download, log=logs.append)
    assert hub.calls == ["s0"] and "téléchargement" in logs[0]


def test_interrupted_session_resumes_without_redownloading(env):
    hub, work, drive = env
    kept = selection(index_all(hub, work, drive))
    hub.fail_on = "s1"
    with pytest.raises(ConnectionError):
        extract_all(hub, work, drive, kept)
    assert not (work / "shard").exists()            # supprimé même en cas d'erreur
    hub.calls, hub.fail_on = [], None
    shutil.rmtree(work)                             # nouvelle session Colab : disque vide
    receipts = extract_all(hub, work, drive, kept)
    assert hub.calls == ["s1", "s2"]                # s0 n'est pas retéléchargé
    assert sum(r["lignes_retenues"] for r in receipts) == len(kept)
    hub.calls = []
    assert extract_all(hub, work, drive, kept) == receipts and hub.calls == []


@pytest.mark.parametrize("damage", ["truncated", "no_receipt", "other_selection", "corrupted_receipt", "altered_audio"])
def test_damaged_or_stale_part_is_rebuilt(env, damage):
    hub, work, drive = env
    kept = selection(index_all(hub, work, drive))
    extract_all(hub, work, drive, kept)
    part, receipt = drive / "part-s0.parquet", drive / "recus" / "s0.json"
    if damage == "truncated":
        part.write_bytes(part.read_bytes()[:100])
    elif damage == "no_receipt":
        receipt.unlink()
    elif damage == "altered_audio":                 # mêmes identifiants, fichier lisible, audio altéré
        rows = pq.read_table(part).to_pylist()
        rows[0]["audio"]["bytes"] = b"autre" + rows[0]["audio"]["bytes"]
        pq.write_table(pa.Table.from_pylist(rows), part)
    elif damage == "corrupted_receipt":
        receipt.write_text("{", encoding="utf-8")
    else:
        kept = [r for r in kept if r["id"] != "10065_10039_000019"]
    hub.calls = []
    extract_all(hub, work, drive, kept)
    assert hub.calls == ["s0"]
    expected = sorted((r for r in kept if r["shard"] == "s0"), key=lambda r: r["ligne"])
    assert pq.read_table(part).column("id").to_pylist() == [r["id"] for r in expected]
    for r in pq.read_table(part).to_pylist():
        assert r["audio"]["bytes"] == f"OPUS-{r['id']}".encode() * 50


def test_interrupted_copy_never_leaves_a_final_file(env, monkeypatch):
    hub, work, drive = env

    def cut(src, dst):
        Path(dst).write_bytes(b"debut")
        raise OSError("coupure pendant la copie")

    with monkeypatch.context() as m:
        m.setattr(mx.shutil, "copyfile", cut)
        with pytest.raises(OSError):
            mx.index_shard("s0", drive / "i.parquet", work, hub.open_remote, hub.download)
    assert not (drive / "i.parquet").exists()
    mx.index_shard("s0", drive / "i.parquet", work, hub.open_remote, hub.download)
    assert pq.read_table(drive / "i.parquet").num_rows == 5


def test_source_changed_since_index_is_detected(env):
    hub, work, drive = env
    kept = selection(index_all(hub, work, drive))
    table = pq.read_table(hub.folder / "s0")
    pq.write_table(table.take(pa.array(range(table.num_rows - 1, -1, -1))), hub.folder / "s0")
    with pytest.raises(ValueError, match="ne correspondent pas"):
        extract_all(hub, work, drive, kept)


def test_unexpected_schema_stops(env):
    hub, work, drive = env
    pq.write_table(pa.Table.from_pylist([row("1_1_000000")]), hub.folder / "s0")
    with pytest.raises(ValueError, match="Colonnes absentes"):
        mx.index_shard("s0", drive / "i.parquet", work, hub.open_remote, hub.download, log=lambda m: None)
    assert not (drive / "i.parquet").exists()


def test_shard_without_selected_rows_gets_empty_part(env):
    hub, work, drive = env
    r = mx.extract_shard("s0", [], drive / "p.parquet", drive / "r.json", work, hub.download)
    assert r["lignes_retenues"] == 0 and pq.read_table(drive / "p.parquet").num_rows == 0
    assert json.loads((drive / "r.json").read_text(encoding="utf-8")) == r
