"""Entraînement du STT scratch (CTC) – reprenable, checkpoints réguliers, conservation 2 derniers + meilleur.

Conçu pour Colab (GPU) mais exécutable sur CPU avec de petites données (tests).
Règles appliquées (§2.8 / §4.5, mêmes principes que pour le TTS) :
- sauvegarde toutes les `save_every_steps` pas OU toutes les `save_every_minutes` minutes ;
- conservation des 2 derniers checkpoints complets + le meilleur (WER de validation) ;
- reprise exacte : modèle, optimiseur, scheduler, pas, époque, graines ;
- journal des heures de calcul consommées (`journal_entrainement.jsonl`).
"""

from __future__ import annotations

import json
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import torch
from torch import nn

from voice_secretary.evaluation.stt_metrics import score
from voice_secretary.stt.scratch_model import CTCModel, STTConfig, greedy_decode, save_checkpoint, text_to_targets

Example = tuple[np.ndarray, str]            # (audio 16 kHz float32, transcription)


@dataclass
class TrainConfig:
    lr: float = 1e-3
    batch_seconds: float = 160.0            # durée audio cumulée par lot (regroupement par longueur)
    max_epochs: int = 40
    max_steps: int | None = None
    save_every_steps: int = 2000
    save_every_minutes: float = 30.0
    eval_every_steps: int = 2000
    eval_max_examples: int = 300
    keep_last: int = 2
    seed: int = 42
    grad_clip: float = 5.0
    augment: bool = True                    # SpecAugment (désactivé seulement pour les tests synthétiques)


def length_batches(durations: Sequence[float], batch_seconds: float, rng: random.Random) -> list[list[int]]:
    """Lots d'exemples de durées proches (moins de remplissage), ordre des lots mélangé."""
    order = sorted(range(len(durations)), key=lambda i: durations[i])
    batches, cur, total = [], [], 0.0
    for i in order:
        if cur and total + durations[i] > batch_seconds:
            batches.append(cur)
            cur, total = [], 0.0
        cur.append(i)
        total += durations[i]
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def collate_audio(examples: list[Example], device: str):
    lengths = torch.tensor([len(a) for a, _ in examples])
    wav = torch.zeros(len(examples), int(lengths.max()))
    for i, (a, _) in enumerate(examples):
        wav[i, : len(a)] = torch.from_numpy(a)
    targets = [torch.tensor(text_to_targets(t), dtype=torch.long) for _, t in examples]
    return (wav.to(device), lengths.to(device), torch.cat(targets).to(device),
            torch.tensor([len(t) for t in targets]).to(device))


class Trainer:
    def __init__(self, out_dir: Path, model_cfg: STTConfig, cfg: TrainConfig, device: str = "cpu",
                 log: Callable[[str], None] = print) -> None:
        self.out, self.cfg, self.device, self.log = Path(out_dir), cfg, device, log
        self.out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.rng = random.Random(cfg.seed)
        self.model = CTCModel(model_cfg).to(device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=0.01)
        self.sched = None
        self.ctc = nn.CTCLoss(blank=0, zero_infinity=True)
        self.scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
        self.step, self.epoch, self.best_wer = 0, 0, float("inf")
        self.compute_seconds = 0.0

    # ------------------------------------------------------------------ checkpoints
    def _state(self) -> dict:
        return {"model": self.model.state_dict(), "opt": self.opt.state_dict(),
                "sched": self.sched.state_dict() if self.sched else None, "scaler": self.scaler.state_dict(),
                "step": self.step, "epoch": self.epoch, "best_wer": self.best_wer,
                "compute_seconds": self.compute_seconds, "rng": self.rng.getstate(),
                "np_rng": np.random.get_state(), "torch_rng": torch.get_rng_state()}

    def save(self) -> Path:
        path = self.out / f"ckpt_{self.step:07d}.pt"
        torch.save(self._state(), path)
        ckpts = sorted(self.out.glob("ckpt_*.pt"))
        for old in ckpts[: -self.cfg.keep_last]:            # règle : 2 derniers + meilleur (dossier best/)
            old.unlink()
        self.log(f"checkpoint {path.name} (heures de calcul : {self.compute_seconds / 3600:.2f})")
        return path

    def resume(self) -> bool:
        ckpts = sorted(self.out.glob("ckpt_*.pt"))
        if not ckpts:
            return False
        s = torch.load(ckpts[-1], map_location=self.device, weights_only=False)
        self.model.load_state_dict(s["model"])
        self.opt.load_state_dict(s["opt"])
        self._sched_state = s["sched"]
        self.scaler.load_state_dict(s["scaler"])
        self.step, self.epoch, self.best_wer = s["step"], s["epoch"], s["best_wer"]
        self.compute_seconds = s["compute_seconds"]
        self.rng.setstate(s["rng"])
        np.random.set_state(s["np_rng"])
        torch.set_rng_state(s["torch_rng"])
        self.log(f"reprise depuis {ckpts[-1].name} (pas {self.step}, époque {self.epoch})")
        return True

    def journal(self, **entry) -> None:
        with (self.out / "journal_entrainement.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "step": self.step,
                                "heures_calcul": round(self.compute_seconds / 3600, 3), **entry},
                               ensure_ascii=False) + "\n")

    # ------------------------------------------------------------------ évaluation
    def evaluate(self, examples: list[Example]) -> dict:
        self.model.eval()
        refs, hyps = [], []
        with torch.inference_mode():
            for i in range(0, len(examples), 16):
                chunk = examples[i:i + 16]
                wav, lengths, _, _ = collate_audio(chunk, self.device)
                lp, out_len = self.model(wav, lengths)
                hyps += greedy_decode(lp.float().cpu(), out_len.cpu())
                refs += [t for _, t in chunk]
        self.model.train()
        s = score(refs, hyps)
        return {"wer": s.wer, "cer": s.cer, "exemples": [(r, h) for r, h in zip(refs[:3], hyps[:3])]}

    # ------------------------------------------------------------------ boucle
    def fit(self, train: Sequence[Example], val: list[Example], hours_budget: float | None = None,
            durations: Sequence[float] | None = None) -> dict:
        """`train` peut être paresseux (décodage à l'accès) : fournir alors `durations` (métadonnées)
        pour ne pas décoder tout l'audio d'avance (48 h décodées ≈ 11 Go de RAM)."""
        durations = list(durations) if durations is not None else [len(a) / 16000 for a, _ in train]
        n_batches = len(length_batches(durations, self.cfg.batch_seconds, random.Random(0)))
        total = self.cfg.max_steps or self.cfg.max_epochs * n_batches
        self.sched = torch.optim.lr_scheduler.OneCycleLR(self.opt, max_lr=self.cfg.lr, total_steps=total,
                                                         pct_start=0.08)
        if getattr(self, "_sched_state", None):
            self.sched.load_state_dict(self._sched_state)
            self.sched.total_steps = total      # la reprise peut prolonger l'entraînement (plus d'époques)
        last_save = time.time()
        self.model.train()
        val = val[: self.cfg.eval_max_examples]
        while self.epoch < self.cfg.max_epochs and self.step < total:
            for batch in length_batches(durations, self.cfg.batch_seconds, self.rng):
                t0 = time.time()
                wav, lengths, targets, target_lengths = collate_audio([train[i] for i in batch], self.device)
                with torch.autocast("cuda", enabled=self.device.startswith("cuda")):
                    lp, out_len = self.model(wav, lengths, augment=self.cfg.augment)
                loss = self.ctc(lp.float(), targets, out_len, target_lengths)
                self.opt.zero_grad(set_to_none=True)
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.opt)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.scaler.step(self.opt)
                self.scaler.update()
                self.sched.step()
                self.step += 1
                self.compute_seconds += time.time() - t0
                if self.step % 50 == 0:
                    self.log(f"pas {self.step}/{total} perte {loss.item():.3f}")
                if self.step % self.cfg.eval_every_steps == 0 and val:
                    self._eval_and_keep_best(val)
                if (self.step % self.cfg.save_every_steps == 0
                        or time.time() - last_save > self.cfg.save_every_minutes * 60):
                    self.save()
                    last_save = time.time()
                if hours_budget is not None and self.compute_seconds / 3600 >= hours_budget:
                    self.log("budget de calcul atteint : arrêt (le plan de repli s'applique si besoin)")
                    self.save()
                    return self._finish(val)
                if self.step >= total:
                    break
            self.epoch += 1
        return self._finish(val)

    def _eval_and_keep_best(self, val: list[Example]) -> dict:
        r = self.evaluate(val)
        self.journal(event="evaluation", wer=round(r["wer"], 4), cer=round(r["cer"], 4), exemples=r["exemples"])
        self.log(f"validation : WER {r['wer']:.3f}  CER {r['cer']:.3f}  ex. {r['exemples'][:1]}")
        if r["wer"] < self.best_wer:
            self.best_wer = r["wer"]
            save_checkpoint(self.out / "best", self.model, {"step": self.step, "val_wer": r["wer"],
                                                            "val_cer": r["cer"]})
        return r

    def _finish(self, val: list[Example]) -> dict:
        r = self._eval_and_keep_best(val) if val else {}
        self.save()
        self.journal(event="fin", best_wer=self.best_wer)
        return {"step": self.step, "epoch": self.epoch, "best_wer": self.best_wer,
                "heures_calcul": self.compute_seconds / 3600, **({"last": r} if r else {})}


class LazyAudioDataset:
    """Exemples gardés COMPRESSÉS (octets Opus/FLAC/WAV) et décodés à la demande, en 16 kHz mono."""

    def __init__(self, items: list[tuple[bytes, str]], durations: list[float]) -> None:
        self.items, self.durations = items, durations

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Example:
        import io

        import soundfile as sf

        data, sr = sf.read(io.BytesIO(self.items[i][0]), dtype="float32", always_2d=False)
        if data.ndim == 2:
            data = data.mean(axis=1)
        if sr != 16000:
            import librosa

            data = librosa.resample(data, orig_sr=sr, target_sr=16000)
        return data.astype(np.float32), self.items[i][1]


def export_best(out_dir: Path, target: Path) -> None:
    """Copie le meilleur modèle (poids seuls) vers models/stt_scratch pour l'application."""
    shutil.copytree(Path(out_dir) / "best", target, dirs_exist_ok=True)
