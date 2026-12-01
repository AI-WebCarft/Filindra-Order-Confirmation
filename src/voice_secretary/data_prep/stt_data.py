"""Données du STT scratch : vérification contre les manifests, exclusions de fuite, validation figée.

Aucune fonction ne modifie les données : elles lisent, vérifient et filtrent en mémoire.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

from voice_secretary.data_prep.mls_extract import sha256
from voice_secretary.evaluation.stt_metrics import normalize_for_wer

MAX_TRAIN_S, SEED, N_MLS_VAL, GRAM = 20.0, 42, 300, 8
VALIDATION_FILE = Path(__file__).with_name("stt_validation.json")
COUNTS = {"train": 3193, "validation": 289, "test": 676}


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ fuites et liste de validation
def grams(text: str, n: int = GRAM) -> set[str]:
    w = normalize_for_wer(text).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def leaked_ids(train_texts: list[str], rows: list[dict], share: float = 0.5) -> list[str]:
    """Segments identiques à un texte de train, ou dont ≥ `share` des suites de 8 mots y figurent."""
    seen, exact = set(), set()
    for t in train_texts:
        exact.add(normalize_for_wer(t))
        seen |= grams(t)
    out = []
    for r in rows:
        g = grams(r["transcript"])
        if normalize_for_wer(r["transcript"]) in exact or (g and len(g & seen) / len(g) >= share):
            out.append(r["id"])
    return sorted(out)


def select_validation(dev: list[dict], excluded: list[str], n: int = N_MLS_VAL, seed: int = SEED) -> list[str]:
    """`n` segments répartis également entre locuteurs (tour à tour), indépendamment de l'ordre du fichier."""
    by: dict[str, list[str]] = {}
    for r in dev:
        if r["id"] not in excluded:
            by.setdefault(r["speaker_id"], []).append(r["id"])
    for spk, ids in by.items():
        random.Random(f"{seed}-{spk}").shuffle(ids := sorted(ids))
        by[spk] = ids
    out: list[str] = []
    while len(out) < n and any(by.values()):
        for spk in sorted(by):
            if by[spk] and len(out) < n:
                out.append(by[spk].pop())
    return sorted(out)


def load_validation(path: Path = VALIDATION_FILE) -> dict:
    v = json.loads(path.read_text(encoding="utf-8"))
    if set(v["mls_dev"]) & set(v["mls_dev_exclus"]) or len(set(v["mls_dev"])) != N_MLS_VAL:
        raise ValueError("stt_validation.json incohérent")
    return v


# ------------------------------------------------------------------ chargement vérifié
def check_parts(folder: Path, shards: list[dict], expected: int = 34) -> list[Path]:
    """Chaque part présente, au bon nom, à la bonne taille et au bon SHA-256 ; aucune part en trop."""
    if len(shards) != expected:
        raise ValueError(f"shards.csv : {len(shards)} lignes au lieu de {expected}")
    paths = [folder / f"part-{i:02d}.parquet" for i in range(expected)]
    extra = sorted(p.name for p in folder.glob("part-*.parquet") if p not in paths)
    if extra:
        raise ValueError(f"Parts inattendues : {extra}")
    for i, (p, s) in enumerate(zip(paths, shards, strict=True)):
        if f"train-{i:05d}-of-" not in s["fichier"]:
            raise ValueError(f"shards.csv : ordre inattendu ({s['fichier']})")
        if not p.exists() or p.stat().st_size != int(s["octets_part"]) or sha256(p) != s["sha256_part"]:
            raise ValueError(f"{p.name} absente ou différente de la version vérifiée")
    return paths


def _rows(paths: list[Path], cols: list[str]) -> list[dict]:
    import pyarrow.parquet as pq

    return [r for p in paths for r in pq.read_table(p, columns=cols).to_pylist()]


def _same(got: list[dict], manifest: list[dict], what: str) -> None:
    a = {r["id"]: (r["transcript"], round(float(r["audio_duration"]), 3)) for r in got}
    b = {r["id"]: (r["transcript"], round(float(r["audio_duration"]), 3)) for r in manifest}
    if len(got) != len(a) or len(manifest) != len(b) or a != b:
        raise ValueError(f"{what} : contenu différent du manifest vérifié")


def example(i: str, audio: bytes, text: str, dur: float, **k) -> dict:
    return {"id": i, "audio": audio, "texte": text, "duree": float(dur), **k}


def load_mls_train(folder: Path, man: Path, expected: int = 34) -> list[dict]:
    rows = _rows(check_parts(folder, read_csv(man / "shards.csv"), expected),
                 ["id", "audio", "audio_duration", "transcript"])
    _same(rows, read_csv(man / "segments_selectionnes.csv"), "MLS train")
    return [example(r["id"], r["audio"]["bytes"], r["transcript"], r["audio_duration"]) for r in rows
            if r["audio_duration"] <= MAX_TRAIN_S]


def load_mls_split(folder: Path, man: Path, split: str) -> list[dict]:
    rows = _rows([folder / f"{split}.parquet"], ["id", "audio", "audio_duration", "transcript"])
    _same(rows, read_csv(man / f"{split}_manifest.csv"), f"MLS {split}")
    return [example(r["id"], r["audio"]["bytes"], r["transcript"], r["audio_duration"]) for r in rows]


def load_fleurs(rows, manifest: list[dict], split: str) -> list[dict]:
    """`rows` : exemples FLEURS (audio non décodé), comparés ligne à ligne au manifest vérifié."""
    man = [m for m in manifest if m["split"] == split]
    out = []
    for k, (r, m) in enumerate(zip(rows, man, strict=True)):
        if (str(r["id"]), int(r["num_samples"]), r["transcription"]) != (m["id"], int(m["num_samples"]),
                                                                          m["transcription"]):
            raise ValueError(f"FLEURS {split}, ligne {k} : différente du manifest vérifié")
        out.append(example(f"fleurs-{split}-{k:04d}", r["audio"]["bytes"], r["transcription"],
                           int(r["num_samples"]) / 16000, genre={"0": "H", "1": "F"}.get(m["genre"], "?")))
    return out


def clean_train(rows: list[dict]) -> list[dict]:
    """Segments ≤ 20 s, audio non vide, sans doublon exact (mêmes octets)."""
    seen, out = set(), []
    for r in rows:
        if not r["audio"]:
            raise ValueError(f"{r['id']} : audio vide")
        h = hashlib.sha256(r["audio"]).digest()
        if r["duree"] <= MAX_TRAIN_S and h not in seen:
            seen.add(h)
            out.append(r)
    return out


def validation_sets(mls_dev: list[dict], fleurs_val: list[dict], v: dict) -> dict[str, list[dict]]:
    wanted = set(v["mls_dev"])
    mls = [r for r in mls_dev if r["id"] in wanted]
    if len(mls) != len(wanted) or len(fleurs_val) != v["fleurs_validation"]:
        raise ValueError("Validation incomplète")
    return {"mls_dev": mls, "fleurs_validation": fleurs_val}


def check_no_leak(train: list[dict], val: dict[str, list[dict]]) -> None:
    audio = {hashlib.sha256(r["audio"]).digest() for r in train}
    texts = [r["texte"] for r in train]
    for name, rows in val.items():
        if any(hashlib.sha256(r["audio"]).digest() in audio for r in rows):
            raise ValueError(f"{name} : un audio figure aussi dans train")
        bad = leaked_ids(texts, [{"id": r["id"], "transcript": r["texte"]} for r in rows])
        if bad:
            raise ValueError(f"{name} : textes recoupant train : {bad[:5]}")
