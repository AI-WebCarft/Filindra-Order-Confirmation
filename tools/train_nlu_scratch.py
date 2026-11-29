"""Entraîne le NLU « from scratch » (configuration B) sur data/nlu/train.jsonl, sélection sur val.jsonl.

Usage : .venv\\Scripts\\python.exe tools\\train_nlu_scratch.py [--epochs 40] [--device cpu]
- Graine 42, poids initialisés aléatoirement, aucun pré-entraînement.
- Arrêt anticipé sur la trame exacte de VALIDATION (le test n'est jamais regardé ici – §5.1).
- Petit modèle (≈ 1 à 2 M paramètres) : entraînement réaliste sur CPU (quelques minutes),
  ou sur Colab avec --device cuda.
Sorties : models/nlu_scratch/ (non versionné) + data/manifests/nlu_scratch_training.json (versionné).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from voice_secretary.evaluation.nlu_metrics import evaluate, load_jsonl  # noqa: E402
from voice_secretary.nlu.scratch_model import (  # noqa: E402
    INTENTS, TAGS, JointNLU, NLUConfig, Vocab, collate, save_checkpoint,
)
from voice_secretary.nlu.scratch_nlu import ScratchNLU  # noqa: E402

SEED = 42
# Remplacement aléatoire de mots par <unk> : force le modèle à s'appuyer sur les caractères et le
# contexte pour les valeurs jamais vues (noms, rues). 5 % → 15 % après le diagnostic bout en bout.
WORD_DROPOUT = 0.15


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def encode(records, vocab, max_len):
    items = []
    for r in records:
        w, c = vocab.encode(r["tokens"], max_len)
        tags = [TAGS.index(t) for t in r["bio_tags"][: max_len - 1]]
        items.append((w, c, INTENTS.index(r["intent"]), tags))
    return items


def batches(items, size, shuffle, rng):
    idx = list(range(len(items)))
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), size):
        chunk = [items[j] for j in idx[i:i + size]]
        words, chars = collate([(w, c) for w, c, _, _ in chunk])
        intents = torch.tensor([it for _, _, it, _ in chunk])
        tags = torch.full((len(chunk), words.shape[1] - 1), -100, dtype=torch.long)
        for k, (_, _, _, t) in enumerate(chunk):
            tags[k, : len(t)] = torch.tensor(t, dtype=torch.long)
        yield words, chars, intents, tags


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "nlu_scratch")
    args = ap.parse_args()
    set_seed(SEED)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    train = load_jsonl(ROOT / "data" / "nlu" / "train.jsonl")
    val = load_jsonl(ROOT / "data" / "nlu" / "val.jsonl")
    cfg = NLUConfig()
    vocab = Vocab.build([r["tokens"] for r in train])
    model = JointNLU(len(vocab.words), len(vocab.chars), cfg).to(args.device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Vocabulaire : {len(vocab.words)} mots, {len(vocab.chars)} caractères ; paramètres : {n_params:,}")

    # Mot inconnu simulé (remplacé par <unk> avec une petite probabilité) : apprend à s'appuyer
    # sur les caractères et le contexte pour les noms / rues jamais vus.
    items = encode(train, vocab, cfg.max_len)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * ((len(items) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    ce_intent = nn.CrossEntropyLoss()
    ce_tag = nn.CrossEntropyLoss(ignore_index=-100)
    rng = random.Random(SEED)

    best, best_epoch, history, bad = -1.0, 0, [], 0
    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for words, chars, intents, tags in batches(items, args.batch, True, rng):
            drop = (torch.rand(words.shape) < WORD_DROPOUT) & (words > 2)
            words = words.masked_fill(drop, 1)
            words, chars, intents, tags = (x.to(args.device) for x in (words, chars, intents, tags))
            li, lt = model(words, chars)
            loss = ce_intent(li, intents) + ce_tag(lt.reshape(-1, len(TAGS)), tags.reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(intents)
        model.eval()
        save_checkpoint(args.out / "last", model.cpu(), vocab, {"epoch": epoch})
        model.to(args.device)
        report = evaluate(ScratchNLU(checkpoint=args.out / "last"), val, "val")
        history.append({"epoch": epoch, "train_loss": round(total / len(items), 4), **{
            k: round(getattr(report, k), 4) for k in ("intent_accuracy", "slot_f1", "exact_frame")}})
        print(history[-1])
        if report.exact_frame > best:
            best, best_epoch, bad = report.exact_frame, epoch, 0
            save_checkpoint(args.out, model.cpu(), vocab, {"epoch": epoch, "val_exact_frame": best})
            model.to(args.device)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"Arrêt anticipé (pas d'amélioration depuis {args.patience} époques)")
                break

    import shutil
    shutil.rmtree(args.out / "last", ignore_errors=True)
    final = evaluate(ScratchNLU(checkpoint=args.out), val, "val")
    record = {
        "seed": SEED, "config": cfg.__dict__, "parametres": n_params, "vocabulaire_mots": len(vocab.words),
        "train": len(train), "val": len(val), "meilleure_epoque": best_epoch,
        "duree_s": round(time.time() - t_start, 1), "device": args.device,
        "validation": final.summary(), "historique": history,
        "torch": torch.__version__,
    }
    (ROOT / "data" / "manifests" / "nlu_scratch_training.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(final.summary(), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
