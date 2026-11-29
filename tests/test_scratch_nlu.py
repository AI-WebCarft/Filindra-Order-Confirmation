"""NLU scratch : sauvegarde / chargement, décodage des segments, métriques (modèle minuscule, rapide)."""

import json
from pathlib import Path

import pytest
import torch

from voice_secretary import registry
from voice_secretary.dialogue.state import DialogueState
from voice_secretary.evaluation.nlu_metrics import evaluate, load_jsonl
from voice_secretary.nlu.base import Intent, NLUModel, NLUResult, SlotType
from voice_secretary.nlu.scratch_model import INTENTS, TAGS, JointNLU, NLUConfig, Vocab, collate, save_checkpoint
from voice_secretary.nlu.scratch_nlu import ScratchNLU
from voice_secretary.registry import ModelNotAvailableError

ROOT = Path(__file__).resolve().parents[1]
TINY = NLUConfig(d_model=32, word_dim=24, char_dim=8, char_channels=16, layers=1, heads=2, ff=64, dropout=0.0)


@pytest.fixture(scope="module")
def tiny_checkpoint(tmp_path_factory):
    """Entraîne quelques pas sur 200 phrases : juste assez pour vérifier la chaîne complète."""
    torch.manual_seed(0)
    train = load_jsonl(ROOT / "data" / "nlu" / "train.jsonl")[:200]
    vocab = Vocab.build([r["tokens"] for r in train])
    model = JointNLU(len(vocab.words), len(vocab.chars), TINY)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    for _ in range(30):
        for i in range(0, len(train), 50):
            chunk = train[i:i + 50]
            enc = [vocab.encode(r["tokens"], TINY.max_len) for r in chunk]
            words, chars = collate(enc)
            tags = torch.full((len(chunk), words.shape[1] - 1), -100)
            for k, r in enumerate(chunk):
                tags[k, : len(r["bio_tags"])] = torch.tensor([TAGS.index(t) for t in r["bio_tags"]])
            li, lt = model(words, chars)
            loss = torch.nn.functional.cross_entropy(li, torch.tensor([INTENTS.index(r["intent"]) for r in chunk])) \
                + torch.nn.functional.cross_entropy(lt.reshape(-1, len(TAGS)), tags.reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            opt.step()
    path = tmp_path_factory.mktemp("nlu")
    save_checkpoint(path, model.eval(), vocab, {"epoch": 30})
    return path, train


def test_round_trip_and_training_effect(tiny_checkpoint):
    path, train = tiny_checkpoint
    nlu = ScratchNLU(checkpoint=path)
    report = evaluate(nlu, train[:100], "train-extrait")
    assert report.intent_accuracy > 0.5                  # le modèle a appris quelque chose
    assert report.valid_output_rate == 1.0
    r = nlu.understand("je veux annuler la commande 1042", DialogueState())
    assert isinstance(r, NLUResult) and isinstance(r.intent, Intent)
    assert 0.0 <= r.confidence <= 1.0 and r.model_name == "nlu-scratch"
    assert torch.is_grad_enabled()                       # régression : ne pas couper les gradients globalement


def test_decoding_normalizes_segments(tiny_checkpoint, monkeypatch):
    path, _ = tiny_checkpoint
    nlu = ScratchNLU(checkpoint=path)
    text = "livrez le matin commande mille quarante deux"
    start_nv, start_num = text.index("le matin"), text.index("mille")
    monkeypatch.setattr(nlu, "predict", lambda t: ("modifier_commande", 0.9, [], [
        ("nouvelle_valeur", start_nv, start_nv + 8), ("numero_commande", start_num, len(text))]))
    r = nlu.understand(text, DialogueState())
    assert r.slots == {SlotType.NOUVELLE_VALEUR: "le matin", SlotType.NUMERO_COMMANDE: "1042",
                       SlotType.CHAMP: "créneau"}               # champ déduit de la valeur


def test_incompatible_checkpoint_rejected(tiny_checkpoint, tmp_path):
    path, _ = tiny_checkpoint
    meta = json.loads((path / "config.json").read_text(encoding="utf-8"))
    meta["intents"] = meta["intents"][:-1]
    (tmp_path / "config.json").write_text(json.dumps(meta), encoding="utf-8")
    (tmp_path / "model.pt").write_bytes((path / "model.pt").read_bytes())
    with pytest.raises(ValueError, match="incompatible"):
        ScratchNLU(checkpoint=tmp_path)


def test_missing_checkpoint_means_not_available(tmp_path):
    assert not ScratchNLU.is_ready(tmp_path)
    with pytest.raises(ModelNotAvailableError, match="pas encore entraîné"):
        registry.create("nlu", "nlu-scratch", checkpoint=tmp_path)


class PerfectNLU(NLUModel):
    name = "parfait"

    def __init__(self, records):
        super().__init__()
        self.by_text = {r["text"]: r for r in records}

    def understand(self, text, state):
        r = self.by_text[text]
        return NLUResult(Intent(r["intent"]), {SlotType(s["type"]): s["value"] for s in r["slots"]})


def test_metrics_perfect_and_degraded():
    recs = load_jsonl(ROOT / "data" / "nlu" / "val.jsonl")[:60]
    perfect = evaluate(PerfectNLU(recs), recs, "val")
    assert perfect.intent_accuracy == perfect.slot_f1 == perfect.exact_frame == 1.0

    class AlwaysHorsSujet(NLUModel):
        name = "constant"

        def understand(self, text, state):
            return NLUResult(Intent.HORS_SUJET, {})

    bad = evaluate(AlwaysHorsSujet(), recs, "val")
    assert bad.slot_recall == 0.0 and bad.intent_accuracy < 0.3 and len(bad.errors) > 0
