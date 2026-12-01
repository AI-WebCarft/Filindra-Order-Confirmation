"""Manifests produits par le notebook 03 sur Colab (01/12/2026) : contrôles recalculés, sans audio ni réseau."""

import json
from pathlib import Path

import pandas as pd
import pytest

M = Path(__file__).resolve().parents[1] / "data" / "manifests"
P = M / "mls_plan_b"
OPTS = dict(dtype={"speaker_id": str, "chapter_id": str}, keep_default_na=False)
SOURCE_BYTES = 16_908_857_830          # train MLS, API Hugging Face


@pytest.fixture(scope="module")
def d():
    return {n: pd.read_csv(P / f"{n}.csv", **OPTS) for n in (
        "segments_selectionnes", "chapitres_retenus", "totaux_par_locuteur", "shards", "dev_manifest", "test_manifest")}


def test_segments(d):
    s = d["segments_selectionnes"]
    assert len(s) == 11578 and s.id.is_unique and not s.duplicated(["shard", "ligne"]).any()
    assert round(s.audio_duration.sum() / 3600, 2) == 48.22
    assert s.audio_duration.between(9.99, 20.01).all() and (s.transcript.str.strip() != "").all()
    assert (s.id.str.rsplit("_", n=1).str[0] == s.speaker_id + "_" + s.chapter_id).all()


def test_speakers_and_exact_cap(d):
    s, plan, tot = d["segments_selectionnes"], d["chapitres_retenus"], d["totaux_par_locuteur"]
    cap = json.loads((P / "selection_config.json").read_text(encoding="utf-8"))["plafond_minutes_par_locuteur"] * 60
    t = s.groupby("speaker_id").audio_duration.sum()
    assert len(t) == 142 and t.max() <= cap + 1e-6
    assert (tot.set_index("speaker_id").minutes * 60 - t).abs().max() < 1e-6
    gender = plan.drop_duplicates("speaker_id").set_index("speaker_id").gender
    assert tot.gender.value_counts().to_dict() == {"F": 80, "M": 62}
    assert (tot.set_index("speaker_id").gender == gender[tot.speaker_id]).all()
    planned = plan.groupby("speaker_id").minutes.sum() * 60
    for spk, seconds in t.items():     # plafond atteint (à un clip près), ou tous les segments du plan pris
        assert seconds > cap - 20.01 or abs(seconds - planned[spk]) < 1.0, spk


def test_selection_follows_the_plan(d):
    s = d["segments_selectionnes"]
    rank = {(r.speaker_id, r.chapter_id): r.ordre_tirage for r in d["chapitres_retenus"].itertuples()}
    assert set(zip(s.speaker_id, s.chapter_id)) == set(rank)          # les 190 unités, aucune autre
    for _, g in s.groupby(["speaker_id", "chapter_id"]):
        assert sorted(g.id.str.rsplit("_", n=1).str[1].astype(int)) == list(range(len(g)))


def test_shards(d):
    sh, s = d["shards"], d["segments_selectionnes"]
    assert list(sh.fichier) == [f"french/train-{i:05d}-of-00034.parquet" for i in range(34)]
    assert sh.octets.sum() == SOURCE_BYTES and sh.lignes_retenues.sum() == len(s)
    assert s.groupby("shard").size().to_dict() == {r.fichier: r.lignes_retenues for r in sh.itertuples()
                                                   if r.lignes_retenues}
    assert sh.sha256.str.fullmatch("[0-9a-f]{64}").all() and sh.sha256.is_unique
    assert sh[sh.lignes_retenues > 0].sha256_part.is_unique           # les parts vides sont identiques entre elles
    assert round(sh.octets_part.sum() / 1e9, 2) == 0.76


def test_mls_splits_are_disjoint(d):
    s = d["segments_selectionnes"]
    dev, test = d["dev_manifest"], d["test_manifest"]
    assert (len(dev), len(test)) == (2416, 2426) and dev.id.is_unique and test.id.is_unique
    assert dev.speaker_id.nunique() == test.speaker_id.nunique() == 18
    groups = [set(x.speaker_id) for x in (s, dev, test)]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert not set(test.transcript) & set(s.transcript)
    # Limite connue : 2 vers lus aussi par un autre locuteur dans train. À écarter de la validation.
    assert set(dev[dev.transcript.isin(s.transcript)].id) == {"6318_5565_000001", "6318_5471_000002"}


def test_fleurs():
    f = pd.read_csv(M / "fleurs" / "fleurs_fr_fr.csv", keep_default_na=False)
    for split, n, hours in (("train", 3193, 10.32), ("validation", 289, 0.80), ("test", 676, 1.95)):
        x = f[f.split == split]
        assert len(x) == n and abs(x.duree_s.sum() / 3600 - hours) < 0.01
    assert (f.duree_s - f.num_samples / 16000).abs().max() < 1e-9 and (f.transcription.str.strip() != "").all()
    texts = [set(f[f.split == s].transcription) for s in ("train", "validation", "test")]
    assert not (texts[0] & texts[1] or texts[0] & texts[2] or texts[1] & texts[2])
