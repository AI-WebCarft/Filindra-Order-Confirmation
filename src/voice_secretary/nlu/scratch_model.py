"""Modèle NLU entraîné de zéro (§2.6, §2.7) : Transformer encodeur JOINT intention + slots (BIO).

Ce n'est PAS un modèle génératif : il classe la phrase (11 intentions) et étiquette chaque jeton.
- Entrée d'un jeton = plongement du mot (vocabulaire du train, clé `fold`) + CNN sur les caractères
  (représente aussi les mots jamais vus : noms, rues, nombres).
- Encodeur Transformer (quelques couches), jeton [CLS] pour l'intention.
- Poids initialisés aléatoirement : aucun pré-entraînement.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from voice_secretary.nlu.base import Intent, SlotType
from voice_secretary.text.normalize import fold

PAD, UNK, CLS = "<pad>", "<unk>", "<cls>"
TAGS = ["O"] + [f"{p}-{s.value}" for s in SlotType for p in ("B", "I")]
INTENTS = [i.value for i in Intent]
MAX_WORD_LEN = 20


@dataclass
class NLUConfig:
    d_model: int = 160
    word_dim: int = 128
    char_dim: int = 32
    char_channels: int = 64
    layers: int = 3
    heads: int = 4
    ff: int = 320
    dropout: float = 0.15
    max_len: int = 64


class Vocab:
    def __init__(self, words: list[str], chars: list[str]) -> None:
        self.words = [PAD, UNK, CLS] + words
        self.chars = [PAD, UNK] + chars
        self.w2i = {w: i for i, w in enumerate(self.words)}
        self.c2i = {c: i for i, c in enumerate(self.chars)}

    @classmethod
    def build(cls, token_lists: list[list[str]], min_freq: int = 1) -> "Vocab":
        from collections import Counter

        wc = Counter(fold(t) for toks in token_lists for t in toks)
        cc = Counter(c for toks in token_lists for t in toks for c in t.lower())
        return cls(sorted(w for w, n in wc.items() if n >= min_freq and w), sorted(cc))

    def encode(self, tokens: list[str], max_len: int) -> tuple[list[int], list[list[int]]]:
        tokens = tokens[: max_len - 1]
        wids = [self.w2i[CLS]] + [self.w2i.get(fold(t), self.w2i[UNK]) for t in tokens]
        cids = [[0]] + [[self.c2i.get(c, 1) for c in t.lower()[:MAX_WORD_LEN]] or [1] for t in tokens]
        return wids, cids

    def to_json(self) -> dict:
        return {"words": self.words[3:], "chars": self.chars[2:]}

    @classmethod
    def from_json(cls, d: dict) -> "Vocab":
        return cls(d["words"], d["chars"])


class CharCNN(nn.Module):
    def __init__(self, n_chars: int, char_dim: int, channels: int) -> None:
        super().__init__()
        self.emb = nn.Embedding(n_chars, char_dim, padding_idx=0)
        self.conv = nn.Conv1d(char_dim, channels, kernel_size=3, padding=1)

    def forward(self, chars: torch.Tensor) -> torch.Tensor:      # (B, T, L) → (B, T, C)
        b, t, l = chars.shape
        x = self.emb(chars.view(b * t, l)).transpose(1, 2)      # (B*T, D, L)
        x = torch.relu(self.conv(x))
        mask = (chars.view(b * t, l) == 0).unsqueeze(1)
        x = x.masked_fill(mask, -1e4).max(dim=2).values
        x = x.masked_fill(x < -1e3, 0.0)
        return x.view(b, t, -1)


class JointNLU(nn.Module):
    def __init__(self, n_words: int, n_chars: int, cfg: NLUConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.word = nn.Embedding(n_words, cfg.word_dim, padding_idx=0)
        self.chars = CharCNN(n_chars, cfg.char_dim, cfg.char_channels)
        self.proj = nn.Linear(cfg.word_dim + cfg.char_channels, cfg.d_model)
        self.pos = nn.Embedding(cfg.max_len, cfg.d_model)
        layer = nn.TransformerEncoderLayer(cfg.d_model, cfg.heads, cfg.ff, cfg.dropout,
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, cfg.layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.intent_head = nn.Linear(cfg.d_model, len(INTENTS))
        self.tag_head = nn.Linear(cfg.d_model, len(TAGS))

    def forward(self, words: torch.Tensor, chars: torch.Tensor):
        pad = words == 0
        x = self.proj(torch.cat([self.word(words), self.chars(chars)], dim=-1))
        x = x + self.pos(torch.arange(words.shape[1], device=words.device)).unsqueeze(0)
        x = self.norm(self.encoder(self.drop(x), src_key_padding_mask=pad))
        return self.intent_head(x[:, 0]), self.tag_head(x[:, 1:])   # [CLS] → intention ; jetons → BIO


def collate(batch: list[tuple[list[int], list[list[int]]]]) -> tuple[torch.Tensor, torch.Tensor]:
    t = max(len(w) for w, _ in batch)
    l = max(len(c) for _, cs in batch for c in cs)
    words = torch.zeros(len(batch), t, dtype=torch.long)
    chars = torch.zeros(len(batch), t, l, dtype=torch.long)
    for i, (w, cs) in enumerate(batch):
        words[i, : len(w)] = torch.tensor(w)
        for j, c in enumerate(cs):
            chars[i, j, : len(c)] = torch.tensor(c)
    return words, chars


def save_checkpoint(path: Path, model: JointNLU, vocab: Vocab, meta: dict) -> None:
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "model.pt")
    (path / "config.json").write_text(json.dumps({
        "config": asdict(model.cfg), "vocab": vocab.to_json(), "tags": TAGS, "intents": INTENTS, **meta,
    }, ensure_ascii=False, indent=1), encoding="utf-8")


def load_checkpoint(path: Path) -> tuple[JointNLU, Vocab, dict]:
    meta = json.loads((path / "config.json").read_text(encoding="utf-8"))
    if meta["tags"] != TAGS or meta["intents"] != INTENTS:
        raise ValueError("Checkpoint incompatible : listes d'intentions ou de slots modifiées depuis l'entraînement.")
    vocab = Vocab.from_json(meta["vocab"])
    model = JointNLU(len(vocab.words), len(vocab.chars), NLUConfig(**meta["config"]))
    model.load_state_dict(torch.load(path / "model.pt", map_location="cpu", weights_only=True))
    return model.eval(), vocab, meta
