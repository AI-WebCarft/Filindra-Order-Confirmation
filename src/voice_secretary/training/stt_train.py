"""Entraînement du STT scratch (CTC) : reprise exacte, checkpoints vérifiés, budget GPU persistant.

Conçu pour Colab (GPU) mais exécutable sur CPU avec de petites données (tests).
- L'ordre des lots et le taux d'apprentissage ne dépendent que de (graine, époque, pas) : après une coupure, chaque
  exemple est vu exactement autant de fois que sans coupure.
- Checkpoint = fichier écrit à côté puis renommé, accompagné de son SHA-256. Un fichier abîmé est ignoré au profit du
  précédent ; une configuration ou des données différentes sont refusées.
- Toute valeur non finie arrête l'entraînement sans rien sauvegarder.
- Le temps est compté par `GPUClock` (M0, évaluations et sauvegardes comprises), dans un fichier distinct des
  checkpoints : une coupure ne remet jamais le compteur en arrière.

Ajouts du 21/12/2026, après le diagnostic sur les enregistrements réels (WER 0,62 dès la validation) :
- `wave_augment` : variations des conditions d'enregistrement (`stt_augment`), fonction de (graine, pas, rang) ;
- journal : perte d'entraînement moyenne tous les `log_loss_every` pas, et WER sur un échantillon fixe
  d'entraînement (`probe`) à chaque validation, pour distinguer sous- et sur-apprentissage ;
- `start_from` : poursuivre l'apprentissage à partir d'un modèle exporté (lui-même appris de zéro), vérifié par
  SHA-256 (`init_sha256`) ;
- `select_on` : jeux de validation qui décident du meilleur modèle (les autres restent mesurés et journalisés).
- `workers` (audit du 21/12/2026) : les lots suivants sont décodés et variés dans des fils pendant que le GPU calcule ;
  mêmes lots et mêmes variations qu'en séquentiel (chaque lot est préparé avec son propre numéro de pas).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn

from voice_secretary.evaluation.stt_metrics import normalize_for_wer, score
from voice_secretary.stt.scratch_model import ALPHABET, CTCModel, STTConfig, greedy_decode, text_to_targets
from voice_secretary.training.stt_augment import WaveAugment, augment_wave

Example = tuple[np.ndarray, str]            # (audio 16 kHz float32, transcription)
TEST_LOCK = "test_final_verrou.json"        # écrit avant de lire le test : plus aucun entraînement ensuite


class NonFinite(RuntimeError):
    """Perte, gradients ou sorties non finis : on s'arrête, rien n'est sauvegardé."""


@dataclass
class TrainConfig:
    lr: float = 1e-3
    batch_seconds: float = 160.0            # durée du lot REMPLISSAGE COMPRIS (nombre × plus long)
    max_epochs: int = 40
    max_steps: int | None = None
    save_every_steps: int = 2000
    save_every_minutes: float = 30.0
    eval_every_steps: int = 2000
    keep_last: int = 2
    seed: int = 42
    grad_clip: float = 5.0
    augment: bool = True                    # SpecAugment (désactivé seulement pour M0 et les tests synthétiques)
    schedule: str = "cosinus"               # "constant" pour M0 : on teste la capacité à apprendre, pas la décroissance
    wave_augment: bool = False              # variations d'enregistrement sur le signal (stt_augment)
    init_sha256: str = ""                   # modèle de départ attendu par start_from ("" : départ de zéro)
    select_on: tuple[str, ...] = ()         # jeux qui décident du meilleur modèle ; vide : tous
    log_loss_every: int = 50                # perte moyenne écrite dans le journal tous les N pas


# Champs ajoutés après le premier entraînement : laissés à leur valeur par défaut, ils ne changent pas l'empreinte,
# pour que les checkpoints existants restent relisibles (reprise, relecture après le test final).
_ADDED = {"wave_augment": False, "init_sha256": "", "select_on": (), "log_loss_every": 50}


def config_identity(cfg: TrainConfig) -> dict:
    return {k: v for k, v in asdict(cfg).items() if k not in _ADDED or v != _ADDED[k]}


# ------------------------------------------------------------------ écritures atomiques
def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    write_atomic(path, json.dumps(obj, ensure_ascii=False, indent=1).encode("utf-8"))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def _side(path: Path) -> Path:
    return path.with_name(path.name + ".json")


def save_verified(path: Path, obj, info: dict | None = None) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp)
    digest = file_sha256(tmp)
    os.replace(tmp, path)
    write_json(_side(path), {"sha256": digest, **(info or {})})        # en dernier : atteste le fichier


def verified_info(path: Path) -> dict | None:
    try:
        info = json.loads(_side(path).read_text(encoding="utf-8"))
        return info if info["sha256"] == file_sha256(path) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


# ------------------------------------------------------------------ budget GPU
class GPUClock:
    """Compteur d'heures sur Drive. Une session coupée compte pour un intervalle entier de plus (jamais de moins)."""

    def __init__(self, path: Path, limit_h: float, interval: float = 60.0, now: Callable[[], float] = time.monotonic):
        self.path, self.limit_h, self.interval, self.now = Path(path), limit_h, interval, now
        self.base, self.t0 = 0.0, None
        if self.path.exists():                          # illisible → erreur : on ne repart jamais de zéro
            d = json.loads(self.path.read_text(encoding="utf-8"))
            self.base = float(d["secondes"]) + (interval if d["ouvert"] else 0.0)

    @property
    def hours(self) -> float:
        return (self.base + (self.now() - self.t0 if self.t0 is not None else 0.0)) / 3600

    @property
    def remaining(self) -> float:
        return self.limit_h - self.hours

    def _write(self, opened: bool) -> None:
        write_json(self.path, {"secondes": self.hours * 3600, "ouvert": opened, "plafond_h": self.limit_h})
        self.last = self.now()

    def tick(self) -> None:
        if self.t0 is not None and self.now() - self.last >= self.interval:
            self._write(True)

    def __enter__(self) -> "GPUClock":
        self.t0 = self.now()
        self._write(True)
        return self

    def __exit__(self, *exc) -> None:
        self.base, self.t0 = self.hours * 3600, None
        self._write(False)


def plan_steps(remaining_h: float, step_s: float, eval_s: float, batches_per_epoch: int, cfg: TrainConfig,
               reserve_h: float = 0.3, safety: float = 0.85, min_epochs: int = 5) -> int:
    """Nombre de pas tenant dans le budget : le taux d'apprentissage doit pouvoir descendre jusqu'au bout."""
    steps = int((remaining_h - reserve_h) * 3600 * safety / (step_s + eval_s / cfg.eval_every_steps))
    if steps < min_epochs * batches_per_epoch:
        raise RuntimeError(f"Budget insuffisant : {steps} pas, soit {steps / batches_per_epoch:.1f} époque(s) "
                           f"(minimum {min_epochs}). S'arrêter et le signaler.")
    return min(steps, cfg.max_epochs * batches_per_epoch)


# ------------------------------------------------------------------ lots
def length_batches(durations: Sequence[float], batch_seconds: float, rng: random.Random) -> list[list[int]]:
    """Lots de durées proches, composition et ordre variant avec `rng` ; nombre × plus long ≤ `batch_seconds`."""
    noisy = [d * rng.uniform(0.9, 1.1) for d in durations]
    batches, cur, longest = [], [], 0.0
    for i in sorted(range(len(durations)), key=lambda i: (noisy[i], i)):
        longest = max(longest, durations[i])
        if cur and longest * (len(cur) + 1) > batch_seconds:
            batches.append(cur)
            cur, longest = [], durations[i]
        cur.append(i)
    if cur:
        batches.append(cur)
    rng.shuffle(batches)
    return batches


def epoch_batches(durations: Sequence[float], cfg: TrainConfig, epoch: int) -> list[list[int]]:
    return length_batches(durations, cfg.batch_seconds, random.Random(f"{cfg.seed}-{epoch}"))


def learning_rate(step: int, total: int, peak: float, warmup: float = 0.08, schedule: str = "cosinus") -> float:
    """Montée linéaire puis cosinus jusqu'à presque 0 (ou palier constant). Fonction pure du pas."""
    if schedule not in ("cosinus", "constant"):
        raise ValueError(f"calendrier inconnu : {schedule}")
    up = max(1, int(total * warmup))
    if step < up:
        return peak * (step + 1) / up
    if schedule == "constant":
        return peak
    return peak * max(1e-4, 0.5 * (1 + math.cos(math.pi * (step - up + 1) / max(1, total - up))))


def collate_audio(examples: list[Example], device: str):
    lengths = torch.tensor([len(a) for a, _ in examples])
    wav = torch.zeros(len(examples), int(lengths.max()))
    for i, (a, _) in enumerate(examples):
        wav[i, : len(a)] = torch.from_numpy(a)
    targets = [torch.tensor(text_to_targets(t), dtype=torch.long) for _, t in examples]
    return (wav.to(device), lengths.to(device), torch.cat(targets).to(device),
            torch.tensor([len(t) for t in targets]).to(device))


class Ahead:
    """Prépare à l'avance les lots `(pas, époque, position, indices)` fournis par `items`.

    `workers = 0` : préparation au moment voulu, dans le fil principal (comportement d'origine).
    Sinon `depth` lots sont préparés en avance dans `workers` fils. Le résultat ne dépend pas du nombre de fils.
    """

    def __init__(self, prepare: Callable, items, workers: int = 0, depth: int | None = None) -> None:
        self.prepare, self.items = prepare, iter(items)
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="lots") if workers > 0 else None
        self.queue: deque = deque()
        for _ in range((depth or 2 * workers) if self.pool else 0):
            self._push()

    def _push(self) -> None:
        item = next(self.items, None)
        if item is not None:
            self.queue.append((item, self.pool.submit(self.prepare, item[-1], item[0])))

    def next(self):
        if self.pool is None:
            item = next(self.items)
            return item, self.prepare(item[-1], item[0])
        item, future = self.queue.popleft()
        self._push()
        return item, future.result()

    def close(self) -> None:
        if self.pool is not None:
            self.pool.shutdown(wait=False, cancel_futures=True)


def batch_plan(durations: Sequence[float], cfg: TrainConfig, step: int, epoch: int, pos: int, total: int):
    """(pas, époque, position, indices) à partir d'un état donné : exactement l'ordre de la boucle d'origine."""
    batches = epoch_batches(durations, cfg, epoch)
    while step < total:
        if pos >= len(batches):
            epoch, pos = epoch + 1, 0
            batches = epoch_batches(durations, cfg, epoch)
            continue
        yield step, epoch, pos, batches[pos]
        step, pos = step + 1, pos + 1


def data_fingerprint(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------ entraînement
class Trainer:
    def __init__(self, out_dir: Path, model_cfg: STTConfig, cfg: TrainConfig, device: str = "cpu",
                 log: Callable[[str], None] = print, data_id: str = "", workers: int = 0) -> None:
        self.out, self.cfg, self.device, self.log = Path(out_dir), cfg, device, log
        self.workers = workers                  # fils de préparation des lots : n'entre pas dans l'empreinte
        self.out.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        self.model = CTCModel(model_cfg).to(device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=0.01)
        self.ctc = nn.CTCLoss(blank=0, zero_infinity=True)
        self.scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
        self.step, self.epoch, self.pos, self.best_wer = 0, 0, 0, float("inf")
        self.recorded_hours, self.resumed = 0.0, False
        self.fingerprint = data_fingerprint(asdict(model_cfg), config_identity(cfg), ALPHABET, data_id)
        self.probe: list[Example] = []
        self._losses: list[float] = []
        self._ready = None                      # (lot décodé, lot varié) préparé en avance pour le pas en cours

    # -------------------------------------------------------------- checkpoints
    def _state(self) -> dict:
        return {"fingerprint": self.fingerprint, "model": self.model.state_dict(), "opt": self.opt.state_dict(),
                "scaler": self.scaler.state_dict(), "step": self.step, "epoch": self.epoch, "pos": self.pos,
                "best_wer": self.best_wer, "heures": self.recorded_hours, "np_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

    def _check_weights(self) -> None:
        if not all(torch.isfinite(p).all() for p in self.model.state_dict().values() if p.is_floating_point()):
            raise NonFinite(f"poids non finis au pas {self.step}")

    def save(self) -> Path:
        self._check_weights()
        path = self.out / f"ckpt_{self.step:07d}.pt"
        save_verified(path, self._state(), {"step": self.step, "fingerprint": self.fingerprint})
        for old in sorted(self.out.glob("ckpt_*.pt"))[: -self.cfg.keep_last]:   # 2 derniers + best.pt
            old.unlink()
            _side(old).unlink(missing_ok=True)
        self.log(f"checkpoint {path.name} (budget consommé : {self.recorded_hours:.2f} h)")
        return path

    def resume(self) -> bool:
        ckpts = sorted(self.out.glob("ckpt_*.pt"), reverse=True)
        for path in ckpts:
            info = verified_info(path)
            if info is None:
                self.log(f"⚠️ {path.name} abîmé ou incomplet : ignoré")
                continue
            if info.get("fingerprint") != self.fingerprint:
                raise ValueError(f"{path.name} : configuration ou données différentes, reprise refusée")
            s = torch.load(path, map_location="cpu", weights_only=False)        # fichier du projet, SHA-256 vérifié
            self.model.load_state_dict(s["model"])
            self.opt.load_state_dict(s["opt"])
            self.scaler.load_state_dict(s["scaler"])
            self.step, self.epoch, self.pos, self.best_wer = s["step"], s["epoch"], s["pos"], s["best_wer"]
            self.recorded_hours = s["heures"]
            np.random.set_state(s["np_rng"])
            torch.set_rng_state(s["torch_rng"])                                 # doit rester sur CPU
            if s["cuda_rng"] and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(s["cuda_rng"])
            best = verified_info(self.out / "best.pt")
            if best is None and self.best_wer < float("inf"):
                raise ValueError("best.pt absent ou abîmé : s'arrêter et le signaler")
            if best and best.get("fingerprint") != self.fingerprint:
                raise ValueError("best.pt vient d'une autre configuration : s'arrêter et le signaler")
            if best:
                self.best_wer = min(self.best_wer, best["val_wer"])
            self.resumed = True
            self.log(f"reprise depuis {path.name} (pas {self.step}, époque {self.epoch})")
            return True
        if ckpts or (self.out / "best.pt").exists():
            raise ValueError("Aucun checkpoint valide alors qu'un entraînement existe : s'arrêter et le signaler")
        return False

    def start_from(self, model_file: Path) -> None:
        """Départ depuis les poids d'un modèle exporté (model.pt + config.json), avant tout pas d'entraînement."""
        model_file = Path(model_file)
        if self.step or self.resumed or any(self.out.glob("ckpt_*.pt")) or (self.out / "best.pt").exists():
            raise RuntimeError("start_from seulement au tout début d'un entraînement (aucun checkpoint ici)")
        if not self.cfg.init_sha256:
            raise ValueError("init_sha256 absent de la configuration : modèle de départ non vérifiable")
        digest = file_sha256(model_file)
        if digest != self.cfg.init_sha256:
            raise ValueError(f"{model_file.name} : SHA-256 {digest[:12]}… différent de celui attendu")
        meta = json.loads((model_file.parent / "config.json").read_text(encoding="utf-8"))
        if meta["alphabet"] != ALPHABET or meta["config"] != asdict(self.model.cfg):
            raise ValueError("Le modèle de départ n'a pas la même architecture ou le même alphabet")
        state = torch.load(model_file, map_location="cpu", weights_only=True)
        if not all(torch.isfinite(p).all() for p in state.values() if p.is_floating_point()):
            raise NonFinite("le modèle de départ contient des valeurs non finies")
        self.model.load_state_dict(state)
        self.journal(event="depart", modele=str(model_file), sha256=digest, val_wer_depart=meta.get("val_wer"))
        self.log(f"départ depuis {model_file} (SHA-256 {digest[:12]}…, WER de validation {meta.get('val_wer')})")

    def journal(self, **entry) -> None:
        with (self.out / "journal_entrainement.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "step": self.step,
                                "heures_budget": round(self.recorded_hours, 3), **entry}, ensure_ascii=False) + "\n")

    # -------------------------------------------------------------- évaluation
    def evaluate(self, sets: dict[str, list[Example]]) -> dict:
        """WER par jeu ; `wer` = moyenne des jeux (chacun pèse autant, quelle que soit sa taille)."""
        self.model.eval()
        per = {}
        try:
            with torch.inference_mode():
                for name, examples in sets.items():
                    refs, hyps = [], []
                    for i in range(0, len(examples), 16):
                        chunk = examples[i:i + 16]
                        wav, lengths, _, _ = collate_audio(chunk, self.device)
                        lp, out_len = self.model(wav, lengths)
                        if not torch.isfinite(lp).all():
                            raise NonFinite(f"sorties non finies en validation ({name}), pas {self.step}")
                        hyps += greedy_decode(lp.cpu(), out_len.cpu())
                        refs += [t for _, t in chunk]
                    s = score(refs, hyps)
                    per[name] = {"wer": s.wer, "cer": s.cer, "exemples": list(zip(refs[:2], hyps[:2]))}
        finally:
            self.model.train()
        return {"wer": sum(p["wer"] for p in per.values()) / len(per),
                "cer": sum(p["cer"] for p in per.values()) / len(per), "jeux": per}

    def diagnose(self, examples: list[Example]) -> dict:
        """Par phrase : référence, prédiction, erreurs, part de blancs, longueurs CTC et perte (mode évaluation)."""
        self.model.eval()
        rows = []
        try:
            with torch.inference_mode():
                for i in range(0, len(examples), 8):
                    chunk = examples[i:i + 8]
                    wav, lengths, targets, target_lengths = collate_audio(chunk, self.device)
                    lp, out_len = self.model(wav, lengths)
                    losses = nn.functional.ctc_loss(lp, targets, out_len, target_lengths, reduction="none",
                                                    zero_infinity=True)
                    hyps = greedy_decode(lp.cpu(), out_len.cpu())
                    best = lp.argmax(-1).cpu()
                    for k, (_, ref) in enumerate(chunk):
                        n, t = int(out_len[k]), int(target_lengths[k])
                        s = score([ref], [hyps[k]])
                        rows.append({"reference": normalize_for_wer(ref), "prediction": hyps[k], "wer": s.wer,
                                     "cer": s.cer, "blancs": float((best[:n, k] == 0).float().mean()),
                                     "trames": n, "caracteres": t, "trames_par_caractere": n / max(t, 1),
                                     "perte_par_caractere": float(losses[k]) / max(t, 1)})
        finally:
            self.model.train()
        s = score([r["reference"] for r in rows], [r["prediction"] for r in rows])
        return {"wer": s.wer, "cer": s.cer, "blancs": sum(r["blancs"] for r in rows) / len(rows),
                "sorties_vides": sum(not r["prediction"] for r in rows), "phrases": rows}

    # -------------------------------------------------------------- boucle
    def vary(self, examples: list[Example]) -> list[Example]:
        """Variantes d'enregistrement, identiques pour un même (graine, pas, rang) : la reprise reste exacte."""
        if self._ready is not None and examples is self._ready[0]:
            return self._ready[1]                       # déjà préparé en avance pour ce lot (fils de préparation)
        return self._varied(examples, self.step)

    def _varied(self, examples: list[Example], step: int) -> list[Example]:
        if not self.cfg.wave_augment:
            return examples
        return [(augment_wave(a, np.random.default_rng([self.cfg.seed, step, k]), WaveAugment()), t)
                for k, (a, t) in enumerate(examples)]

    def prepare(self, train: Sequence[Example], indices: list[int], step: int):
        """(lot décodé, lot varié) pour le pas `step` : sans état partagé, peut tourner dans un fil."""
        raw = [train[i] for i in indices]
        return raw, self._varied(raw, step)

    def run_prepared(self, prepared, lr: float) -> float:
        """Un pas sur un lot préparé en avance, par `train_step` (même signature qu'avant)."""
        self._ready = prepared
        try:
            return self.train_step(prepared[0], lr)
        finally:
            self._ready = None

    def train_step(self, examples: list[Example], lr: float) -> float:
        wav, lengths, targets, target_lengths = collate_audio(self.vary(examples), self.device)
        with torch.autocast(self.device.split(":")[0], enabled=self.device.startswith("cuda")):
            lp, out_len = self.model(wav, lengths, augment=self.cfg.augment)
        loss = self.ctc(lp, targets, out_len, target_lengths)
        value = loss.item()
        if not math.isfinite(value) or not torch.isfinite(lp.detach()).all():
            raise NonFinite(f"perte ou sorties non finies au pas {self.step} (perte {value})")
        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.opt)
        norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
        if not self.scaler.is_enabled() and not torch.isfinite(norm):
            raise NonFinite(f"gradients non finis au pas {self.step}")
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.scaler.step(self.opt)                      # sur GPU, un débordement ponctuel saute seulement ce pas
        self.scaler.update()
        if self.scaler.is_enabled() and self.scaler.get_scale() < 1:
            raise NonFinite(f"débordements répétés au pas {self.step}")
        return value

    def fit(self, train: Sequence[Example], val, durations: Sequence[float] | None = None,
            clock: GPUClock | None = None, reserve_h: float = 0.2, probe: Sequence[Example] = ()) -> dict:
        """`train` peut être paresseux (décodage à l'accès) : fournir alors `durations` (métadonnées).

        `probe` : quelques phrases d'entraînement (sans variation) mesurées à chaque validation, jamais utilisées pour
        choisir le meilleur modèle. Un grand écart probe / validation signale du sur-apprentissage ; deux WER hauts
        et proches, du sous-apprentissage.
        """
        self.probe = list(probe)
        if (self.out / TEST_LOCK).exists():             # test ouvert : relecture du résultat seulement, aucun pas
            end = self.out / "fin.json"
            if end.exists() and self.resumed:
                r = json.loads(end.read_text(encoding="utf-8"))
                if (r["step"], r["fingerprint"]) == (self.step, self.fingerprint):
                    self.log("test final ouvert : entraînement terminé, rien n'est recalculé")
                    return r
            raise RuntimeError("Le test final a été ouvert : l'entraînement ne peut plus continuer")
        if not self.resumed and any(self.out.glob("ckpt_*.pt")):
            raise RuntimeError("Un entraînement existe déjà ici : appeler resume() d'abord")
        if clock and clock.hours + 1e-6 < self.recorded_hours:
            raise RuntimeError("Compteur GPU inférieur à celui du checkpoint : s'arrêter et le signaler")
        val = {"val": val} if isinstance(val, list) and val else val or {}
        durations = list(durations) if durations is not None else [len(a) / 16000 for a, _ in train]
        if len(durations) != len(train):
            raise ValueError("durées et exemples en nombre différent")
        total = self.cfg.max_steps or sum(len(epoch_batches(durations, self.cfg, e))
                                          for e in range(self.cfg.max_epochs))
        start = self.step
        if start >= total:
            return self._result(total, "termine")
        last_save = time.monotonic()
        ahead = Ahead(lambda indices, step: self.prepare(train, indices, step),
                      batch_plan(durations, self.cfg, self.step, self.epoch, self.pos, total), self.workers)
        try:
            return self._loop(ahead, val, total, start, clock, reserve_h, last_save)
        finally:
            ahead.close()

    def _loop(self, ahead: Ahead, val, total: int, start: int, clock: GPUClock | None, reserve_h: float,
              last_save: float) -> dict:
        self.model.train()
        while self.step < total:
            if clock and clock.remaining <= reserve_h:
                self.log("budget de calcul atteint : arrêt")
                if self.step > start:                   # relancé budget épuisé : aucun pas, aucune évaluation
                    self._eval_and_save(val, clock)
                return self._result(total, "budget")
            (self.out / "fin.json").unlink(missing_ok=True)      # l'entraînement reprend : il n'est plus terminé
            (step, epoch, pos, _), examples = ahead.next()
            if step != self.step:
                raise RuntimeError(f"lot préparé pour le pas {step}, attendu {self.step}")
            self.epoch, self.pos = epoch, pos
            loss = self.run_prepared(examples, learning_rate(self.step, total, self.cfg.lr,
                                                             schedule=self.cfg.schedule))
            self.step, self.pos = self.step + 1, self.pos + 1
            self._losses.append(loss)
            if self.step % self.cfg.log_loss_every == 0:
                self.journal(event="perte", perte=round(sum(self._losses) / len(self._losses), 4),
                             lr=learning_rate(self.step - 1, total, self.cfg.lr, schedule=self.cfg.schedule),
                             epoque=self.epoch)
                self._losses = []
            if clock:
                clock.tick()
                self.recorded_hours = clock.hours
            if self.step % 50 == 0:
                self.log(f"pas {self.step}/{total} perte {loss:.3f} lr "
                         f"{learning_rate(self.step - 1, total, self.cfg.lr, schedule=self.cfg.schedule):.2e}")
            if self.step == total:
                break
            if self.step % self.cfg.eval_every_steps == 0 and val:
                self._eval_and_keep_best(val)
            if (self.step % self.cfg.save_every_steps == 0
                    or time.monotonic() - last_save > self.cfg.save_every_minutes * 60):
                self.save()
                last_save = time.monotonic()
        self._eval_and_save(val, clock)
        return self._result(total, "termine")

    def _eval_and_save(self, val: dict, clock: GPUClock | None) -> None:
        if val:
            self._eval_and_keep_best(val)
        if clock:
            self.recorded_hours = clock.hours
        self.save()

    def _result(self, total: int, reason: str) -> dict:
        self.journal(event="fin", raison=reason, best_wer=self.best_wer)
        r = {"step": self.step, "total": total, "epoch": self.epoch, "best_wer": self.best_wer, "raison": reason,
             "heures": self.recorded_hours, "fingerprint": self.fingerprint}
        write_json(self.out / "fin.json", r)
        return r

    def selection(self, r: dict) -> tuple[float, float]:
        """(WER, CER) qui décident du meilleur modèle : moyenne des jeux de `select_on`, ou de tous."""
        if not self.cfg.select_on:
            return r["wer"], r["cer"]                   # comportement d'origine : moyenne de tous les jeux
        names = list(self.cfg.select_on)
        missing = [n for n in names if n not in r["jeux"]]
        if missing:
            raise ValueError(f"select_on : jeux de validation absents {missing}")
        return (sum(r["jeux"][n]["wer"] for n in names) / len(names),
                sum(r["jeux"][n]["cer"] for n in names) / len(names))

    def _eval_and_keep_best(self, val: dict) -> dict:
        r = self.evaluate(val)
        wer, cer = self.selection(r)
        extra = {}
        if self.probe:
            p = self.evaluate({"entrainement": self.probe})["jeux"]["entrainement"]
            extra["entrainement"] = {"wer": round(p["wer"], 4), "cer": round(p["cer"], 4)}
        self.journal(event="evaluation", wer=round(wer, 4), cer=round(cer, 4), wer_tous=round(r["wer"], 4),
                     jeux=r["jeux"], **extra)
        self.log("validation : " + "  ".join(f"{k} WER {v['wer']:.3f}" for k, v in r["jeux"].items())
                 + f"  sélection {wer:.3f}"
                 + (f"  | entraînement WER {extra['entrainement']['wer']:.3f}" if extra else ""))
        if wer < self.best_wer:
            self._check_weights()
            self.best_wer = wer
            meta = {"step": self.step, "val_wer": wer, "val_cer": cer, "select_on": list(self.cfg.select_on),
                    "val_jeux": {k: v["wer"] for k, v in r["jeux"].items()}, "fingerprint": self.fingerprint}
            save_verified(self.out / "best.pt", {"model": self.model.state_dict(),
                                                 "config": asdict(self.model.cfg), "alphabet": ALPHABET}, meta)
        return r


def measure_speed(train, durations, val: dict, model_cfg: STTConfig, cfg: TrainConfig, device: str, work: Path,
                  clock: GPUClock | None = None, steps: int = 60, warm: int = 10,
                  workers: int = 0) -> tuple[float, float]:
    """(secondes par pas, secondes par évaluation) sur de vrais lots, avec un modèle jetable.

    Décodage et variations compris, préparés comme pendant l'entraînement (même nombre de fils) : le nombre de pas
    planifié tient compte du coût réel du CPU.
    """
    t = Trainer(work, model_cfg, replace(cfg, max_steps=None), device, log=lambda m: None, workers=workers)
    batches = [b for e in range(1 + steps) for b in epoch_batches(durations, cfg, e)][:steps]
    ahead = Ahead(lambda indices, step: t.prepare(train, indices, step),
                  [(k, 0, k, b) for k, b in enumerate(batches)], workers)
    t0 = time.perf_counter()
    try:
        for k in range(len(batches)):
            if k == min(warm, len(batches) - 1):
                t0 = time.perf_counter()
            _, examples = ahead.next()
            t.run_prepared(examples, 1e-5)
            if clock:
                clock.tick()
    finally:
        ahead.close()
    step_s = (time.perf_counter() - t0) / (len(batches) - min(warm, len(batches) - 1))
    t0 = time.perf_counter()
    t.evaluate(val)
    return step_s, time.perf_counter() - t0


def check_resume(train, durations, model_cfg: STTConfig, cfg: TrainConfig, device: str, work: Path,
                 clock: GPUClock | None = None, steps: int = 3, tol: float = 0.05) -> list[tuple[float, float]]:
    """Sauvegarde puis reprise réelles, sur l'appareil réel : mêmes pertes avec et sans reprise (à `tol` près sur GPU)."""
    batches = epoch_batches(durations, cfg, 0)

    def run(t: Trainer, first: int) -> list[float]:
        out = []
        for k in range(first, first + steps):
            out.append(t.train_step([train[i] for i in batches[k % len(batches)]], 1e-4))
            t.step += 1
            if clock:
                clock.tick()
        return out

    a = Trainer(work, model_cfg, cfg, device, log=lambda m: None, data_id="essai-reprise")
    run(a, 0)
    a.save()
    straight = run(a, steps)
    b = Trainer(work, model_cfg, cfg, device, log=lambda m: None, data_id="essai-reprise")
    if not b.resume():
        raise RuntimeError("La reprise n'a trouvé aucun checkpoint")
    pairs = list(zip(straight, run(b, steps), strict=True))
    if any(abs(x - y) > tol * max(abs(x), 1e-6) for x, y in pairs):
        raise RuntimeError(f"Reprise différente de l'exécution continue : {pairs}")
    return pairs


class LazyAudioDataset:
    """Exemples gardés COMPRESSÉS (octets Opus/FLAC/WAV) et décodés à la demande, en 16 kHz mono."""

    def __init__(self, items: list[tuple[bytes, str]], durations: list[float]) -> None:
        if len(items) != len(durations):
            raise ValueError("durées et exemples en nombre différent")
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
        if not data.size or not np.isfinite(data).all():
            raise ValueError(f"audio {i} vide ou non fini")
        return data.astype(np.float32), self.items[i][1]


def export_best(out_dir: Path, target: Path) -> dict:
    """Écrit model.pt + config.json (poids seuls) pour l'application, depuis le meilleur modèle vérifié."""
    best = Path(out_dir) / "best.pt"
    info = verified_info(best)
    if info is None:
        raise ValueError("best.pt absent ou abîmé : rien n'est exporté")
    s = torch.load(best, map_location="cpu", weights_only=True)
    if not all(torch.isfinite(p).all() for p in s["model"].values() if p.is_floating_point()):
        raise NonFinite("le meilleur modèle contient des valeurs non finies : rien n'est exporté")
    target = Path(target)
    if (target / "config.json").exists() and (target / "model.pt").exists():      # déjà exporté : fichier inchangé
        old = json.loads((target / "config.json").read_text(encoding="utf-8"))
        if old.get("sha256") == info["sha256"] and old.get("model_sha256") == file_sha256(target / "model.pt"):
            return info
    target.mkdir(parents=True, exist_ok=True)
    tmp = target / "model.pt.tmp"
    torch.save(s["model"], tmp)
    os.replace(tmp, target / "model.pt")
    write_json(target / "config.json", {"config": s["config"], "alphabet": s["alphabet"], **info,
                                        "model_sha256": file_sha256(target / "model.pt")})
    return info
