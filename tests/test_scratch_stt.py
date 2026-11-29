"""STT scratch : formes, CTC, sur-apprentissage d'un mini-lot (vérification M0 du pipeline), chargement."""

import numpy as np
import pytest
import torch

from voice_secretary import registry
from voice_secretary.registry import ModelNotAvailableError
from voice_secretary.stt.scratch_model import (
    ALPHABET, CTCModel, STTConfig, greedy_decode, save_checkpoint, targets_to_text, text_to_targets,
)
from voice_secretary.stt.scratch_stt import ScratchSTT

TINY = STTConfig(conv_channels=8, hidden=48, layers=1, dropout=0.0)


def test_targets_round_trip_and_numbers_in_words():
    ids = text_to_targets("Commande 1042, s'il vous plaît !")
    assert targets_to_text(ids) == "commande mille quarante deux s'il vous plaît"
    assert 0 not in ids and max(ids) <= len(ALPHABET)


def test_shapes_and_lengths():
    model = CTCModel(TINY)
    wav = torch.randn(2, 16000)
    lengths = torch.tensor([16000, 8000])
    lp, out_len = model(wav, lengths)
    assert lp.shape[1] == 2 and lp.shape[2] == len(ALPHABET) + 1
    assert out_len[0] == lp.shape[0] and out_len[1] < out_len[0]
    assert torch.allclose(lp.exp().sum(-1), torch.ones_like(lp[..., 0]), atol=1e-4)


def test_overfit_tiny_batch():
    """Le pipeline apprend : deux « mots » (bruits de fréquences différentes) sont mémorisés."""
    torch.manual_seed(0)
    np.random.seed(0)
    t = np.arange(16000) / 16000
    wav = torch.tensor(np.stack([np.sin(2 * np.pi * 300 * t), np.sin(2 * np.pi * 2000 * t)]), dtype=torch.float32)
    texts = ["oui", "non"]
    targets = [torch.tensor(text_to_targets(x)) for x in texts]
    model = CTCModel(TINY)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    ctc = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    lengths = torch.tensor([16000, 16000])
    first = None
    for _ in range(150):
        lp, out_len = model(wav, lengths)
        loss = ctc(lp, torch.cat(targets), out_len, torch.tensor([len(x) for x in targets]))
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.inference_mode():
        lp, out_len = model(wav, lengths)
    assert loss.item() < first * 0.2
    assert greedy_decode(lp, out_len) == texts


def test_checkpoint_and_registry(tmp_path):
    save_checkpoint(tmp_path, CTCModel(TINY), {"epoch": 0})
    stt = ScratchSTT(checkpoint=tmp_path)
    r = stt.transcribe(np.zeros(8000, dtype=np.float32), 8000)       # rééchantillonnage 8 → 16 kHz
    assert isinstance(r.text, str) and r.audio_duration_s == pytest.approx(1.0)
    empty = tmp_path / "vide"
    assert not ScratchSTT.is_ready(empty)
    with pytest.raises(ModelNotAvailableError):
        registry.create("stt", "stt-scratch", checkpoint=empty)
