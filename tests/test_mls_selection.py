import importlib.util
from pathlib import Path

import pytest

from voice_secretary.data_prep.mls_selection import SpeakerCapSelector

ROOT = Path(__file__).resolve().parents[1]


def row(spk, chap, seg, dur):
    return {"id": f"{spk}_{chap}_{seg:06d}", "speaker_id": spk, "chapter_id": chap, "audio_duration": dur}


def test_cap_strict_and_order_by_rank_then_segment():
    rank = {("14", "394"): 1, ("14", "500"): 0}       # le livre 500 est tiré en premier
    sel = SpeakerCapSelector(rank, cap_seconds=40)
    rows = sorted([row("14", "394", i, 10) for i in range(5)] + [row("14", "500", i, 15) for i in range(2)],
                  key=lambda r: r["id"])
    assert sel.add_shard(rows) == []                  # locuteur encore ouvert (dernier du shard)
    kept = sel.flush()
    # 500 d'abord (15 + 15 = 30), puis 394 : +10 = 40 ≤ 40, le suivant (50) dépasserait
    assert [(r["chapter_id"], int(r["id"][-6:])) for r in kept] == [("500", 0), ("500", 1), ("394", 0)]
    assert sum(r["audio_duration"] for r in kept) <= 40


def test_speaker_spanning_two_shards_and_string_order():
    rank = {("140", "1"): 0, ("14", "2"): 0}
    sel = SpeakerCapSelector(rank, cap_seconds=1e9)
    # ordre des chaînes : « 140_… » < « 14_… »
    shard1 = [row("140", "1", 0, 5), row("140", "1", 1, 5), row("14", "2", 0, 5)]
    shard2 = [row("14", "2", 1, 5), row("14", "2", 2, 5)]
    out1 = sel.add_shard(sorted(shard1, key=lambda r: r["id"]))
    assert {r["speaker_id"] for r in out1} == {"140"}      # 14 reste ouvert
    out2 = sel.add_shard(shard2)
    out2 += sel.flush()
    assert [r["id"] for r in out2] == ["14_2_000000", "14_2_000001", "14_2_000002"]


def test_rows_outside_plan_ignored():
    sel = SpeakerCapSelector({("1", "1"): 0}, cap_seconds=100)
    sel.add_shard([row("1", "1", 0, 5), row("1", "9", 0, 5)])
    assert [r["chapter_id"] for r in sel.flush()] == ["1"]


def test_unsorted_or_non_contiguous_detected():
    sel = SpeakerCapSelector({("1", "1"): 0, ("2", "1"): 0}, cap_seconds=100)
    with pytest.raises(ValueError, match="non triées"):
        sel.add_shard([row("2", "1", 0, 1), row("1", "1", 0, 1)])
    sel = SpeakerCapSelector({("1", "1"): 0, ("2", "1"): 0}, cap_seconds=100)
    sel.add_shard([row("1", "1", 0, 1), row("2", "1", 0, 1)])
    with pytest.raises(ValueError):
        sel.add_shard([row("1", "1", 1, 1)])          # retour en arrière


def test_notebook_embeds_tested_source():
    """Le notebook Colab contient la source exacte de ce module."""
    import json
    nb = json.loads((ROOT / "notebooks" / "03_stt_data_prep.ipynb").read_text(encoding="utf-8"))
    src = (ROOT / "src" / "voice_secretary" / "data_prep" / "mls_selection.py").read_text(encoding="utf-8")
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    assert any(src.strip() in c for c in cells)
