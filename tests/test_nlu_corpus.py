"""Intégrité du corpus NLU (§5.1) : découpage par gabarit, absence de fuite, BIO cohérent, empreintes."""

import hashlib
import json
from pathlib import Path

import pytest

from voice_secretary.nlu.base import Intent, SlotType
from voice_secretary.nlu.slot_normalize import (
    bio_tags,
    canonical_value,
    infer_champ,
    spans_from_bio,
    tokenize,
)
from voice_secretary.text.normalize import fold

ROOT = Path(__file__).resolve().parents[1]
NLU = ROOT / "data" / "nlu"
MANIFEST = json.loads((ROOT / "data" / "manifests" / "nlu_corpus.json").read_text(encoding="utf-8"))
FILES = {"train": "train.jsonl", "val": "val.jsonl", "test": "test_synth.jsonl"}


def load(split):
    return [json.loads(line) for line in (NLU / FILES[split]).read_text(encoding="utf-8").splitlines() if line]


@pytest.fixture(scope="module")
def corpus():
    return {s: load(s) for s in FILES}


def test_manifest_hashes_match_files():
    for split, info in MANIFEST["splits"].items():
        path = ROOT / info["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info["sha256"], split
        assert sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line) == info["examples"]


def test_sizes_and_all_intents_present(corpus):
    assert len(corpus["train"]) >= 6000
    for split, recs in corpus.items():
        intents = {r["intent"] for r in recs}
        assert intents == {i.value for i in Intent}, split
        assert all(sum(r["intent"] == i for r in recs) >= (100 if split == "train" else 10) for i in intents)


def test_templates_disjoint(corpus):
    t = {s: {r["template_id"] for r in recs} for s, recs in corpus.items()}
    assert not (t["train"] & t["val"]) and not (t["train"] & t["test"]) and not (t["val"] & t["test"])


def test_no_text_leak(corpus):
    train = {fold(r["text"]) for r in corpus["train"]}
    fewshot = {fold(json.loads(line)["text"]) for line in (NLU / "fewshot_qwen.jsonl").read_text(encoding="utf-8").splitlines() if line}
    for split in ("val", "test"):
        texts = {fold(r["text"]) for r in corpus[split]}
        assert not (texts & train), split
        assert not (texts & fewshot), split


def test_reserved_values_only_in_test(corpus):
    import importlib.util
    spec = importlib.util.spec_from_file_location("b", ROOT / "tools" / "build_nlu_corpus.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    pools = (b.NAMES, b.PRODUCTS, b.MOTIFS)
    reserved = {split: {fold(v) for pool in pools for v in pool[i]}
                for i, split in enumerate(("train", "val", "test"))}
    assert not (reserved["train"] & reserved["val"]) and not (reserved["train"] & reserved["test"])
    assert not (reserved["val"] & reserved["test"])
    for split in ("train", "val", "test"):
        others = set().union(*(v for k, v in reserved.items() if k != split))
        used = {fold(s["text"]) for r in corpus[split] for s in r["slots"]}
        assert not (used & others), split                 # aucune valeur d'un autre réservoir
        assert used & reserved[split], split


def test_demo_customer_names_absent_from_corpus(corpus):
    """Les clients fictifs utilisés par les scénarios bout en bout ne doivent pas être appris."""
    seed = json.loads((ROOT / "data" / "orders" / "orders_seed.json").read_text(encoding="utf-8"))
    last_names = {fold(c["last_name"]) for c in seed["customers"]}
    for recs in corpus.values():
        for r in recs:
            for s in r["slots"]:
                if s["type"] == "nom":
                    text = f" {fold(s['text'])} "
                    assert not any(f" {n} " in text or f" {n.split()[-1]} " in text for n in last_names), s


def test_number_values_consistent_with_voice_pipeline(corpus):
    """Régression : la valeur de référence d'un numéro doit être celle que produit la chaîne vocale."""
    from voice_secretary.text.normalize import normalize_spoken_numbers
    from voice_secretary.text.numbers import words_to_int
    for recs in corpus.values():
        for r in recs:
            for s in r["slots"]:
                if s["type"] == "numero_commande":
                    spoken = normalize_spoken_numbers(s["text"]).replace(" ", "")
                    expected = spoken if spoken.isdigit() else str(words_to_int(s["text"]))
                    assert s["value"] == expected, (r["text"], s)


def test_bio_consistent_with_slots(corpus):
    for recs in corpus.values():
        for r in recs:
            toks = tokenize(r["text"])
            assert [t for t, _, _ in toks] == r["tokens"]
            assert len(r["tokens"]) == len(r["bio_tags"])
            spans = spans_from_bio(toks, r["bio_tags"])
            expected = sorted((s["type"], s["start"], s["end"]) for s in r["slots"])
            # le segment reconstruit couvre les mêmes jetons (bords éventuellement réajustés aux jetons)
            assert [(t, r["text"][a:b].strip()) for t, a, b in sorted(spans)] == \
                   [(t, r["text"][a:b].strip()) for t, a, b in expected], r["text"]
            for s in r["slots"]:
                assert SlotType(s["type"])
                assert s["value"] is not None and s["text"] == r["text"][s["start"]:s["end"]]


# --------------------------------------------------------------- normalisation des slots
@pytest.mark.parametrize("slot,text,value", [
    ("numero_commande", "mille quarante deux", "1042"), ("numero_commande", "#1042", "1042"),
    ("numero_commande", "1 042", "1042"), ("code_postal", "20 250", "20250"),
    ("numero_commande", "2000 559", "2559"),        # forme « STT » de deux mille cinq cent cinquante-neuf
    ("numero_commande", "1000 42", "1042"), ("code_postal", "75 011", "75011"),
    ("code_postal", "vingt mille deux cent cinquante", "20250"), ("code_postal", "dix mille", "10000"),
    ("champ", "l'horaire de livraison", "créneau"), ("champ", "mon adresse", "adresse"),
    ("champ", "la quantité commandée", "quantité"), ("champ", "le prix", None),
    ("nom", " Sara Benali, ", "Sara Benali"), ("numero_commande", "bonjour", None),
])
def test_canonical_value(slot, text, value):
    assert canonical_value(slot, text) == value


@pytest.mark.parametrize("value,champ", [
    ("le matin", "créneau"), ("dans l'après-midi", "créneau"), ("12 rue Pasteur, 75011 Paris", "adresse"),
    ("trois", "quantité"), ("4", "quantité"), ("bleu", None),
])
def test_infer_champ(value, champ):
    assert infer_champ(value) == champ


def test_bio_round_trip_with_apostrophes():
    text = "changez l'adresse de livraison pour le 8 rue Carnot, 69002 Lyon"
    start = text.index("l'adresse")
    spans = [("champ", start, start + len("l'adresse de livraison"))]
    tokens, tags = bio_tags(text, spans)
    assert tags[tokens.index("l")] == "B-champ" and tags[tokens.index("livraison")] == "I-champ"
    assert spans_from_bio(tokenize(text), tags) == spans
