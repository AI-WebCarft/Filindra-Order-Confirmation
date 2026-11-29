"""Évaluation de la compréhension (§2.7, §5.2) : même protocole pour Qwen (A1) et le NLU scratch (B).

Métriques :
- précision et F1 macro des intentions ;
- F1 des slots : un slot est juste si (type, valeur canonique) est exact ;
- trame exacte : intention ET ensemble des slots exacts ;
- taux de sorties exploitables (JSON valide pour Qwen ; toujours 100 % pour le scratch) ;
- latence moyenne et 95e centile (même machine).
Les valeurs sont comparées après normalisation légère (casse, accents, espaces) pour ne pas
pénaliser une différence de forme (« Sara Benali » / « sara benali »).
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from voice_secretary.dialogue.state import DialogueState
from voice_secretary.nlu.base import Intent, NLUModel
from voice_secretary.nlu.schema import NLUFormatError
from voice_secretary.text.normalize import fold


def load_jsonl(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _norm_value(slot_type: str, value: str) -> str:
    v = fold(str(value))
    if slot_type == "champ":
        return {"creneau": "créneau", "quantite": "quantité"}.get(v, v)
    return v


def gold_slots(record: dict) -> set[tuple[str, str]]:
    return {(s["type"], _norm_value(s["type"], s["value"])) for s in record["slots"]}


@dataclass
class NLUReport:
    model: str
    dataset: str
    n: int
    intent_accuracy: float
    intent_macro_f1: float
    slot_precision: float
    slot_recall: float
    slot_f1: float
    exact_frame: float
    valid_output_rate: float
    latency_mean_s: float
    latency_p95_s: float
    per_intent_f1: dict[str, float] = field(default_factory=dict)
    errors: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        d = {k: v for k, v in self.__dict__.items() if k != "errors"}
        return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()}


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r else 0.0


def evaluate(model: NLUModel, records: list[dict], dataset: str,
             progress: Callable[[int, int], None] | None = None, keep_errors: int = 50) -> NLUReport:
    tp = fp = fn = exact = valid = 0
    y_true, y_pred, latencies, errors = [], [], [], []
    for i, rec in enumerate(records):
        t0 = time.perf_counter()
        try:
            r = model.understand(rec["text"], DialogueState())
            pred_intent, pred_slots, ok = r.intent.value, {(s.value, _norm_value(s.value, v)) for s, v in r.slots.items()}, True
        except NLUFormatError:
            pred_intent, pred_slots, ok = "__invalide__", set(), False
        latencies.append(time.perf_counter() - t0)
        gold = gold_slots(rec)
        tp += len(gold & pred_slots)
        fp += len(pred_slots - gold)
        fn += len(gold - pred_slots)
        valid += ok
        y_true.append(rec["intent"])
        y_pred.append(pred_intent)
        good = pred_intent == rec["intent"] and pred_slots == gold
        exact += good
        if not good and len(errors) < keep_errors:
            errors.append({"text": rec["text"], "gold_intent": rec["intent"], "pred_intent": pred_intent,
                           "gold_slots": sorted(gold), "pred_slots": sorted(pred_slots)})
        if progress:
            progress(i + 1, len(records))

    per_intent = {}
    for intent in (i.value for i in Intent):
        tpi = sum(1 for t, p in zip(y_true, y_pred) if t == p == intent)
        fpi = sum(1 for t, p in zip(y_true, y_pred) if p == intent and t != intent)
        fni = sum(1 for t, p in zip(y_true, y_pred) if t == intent and p != intent)
        if tpi + fni:   # intentions présentes dans le jeu
            per_intent[intent] = round(_f1(tpi / (tpi + fpi) if tpi + fpi else 0.0, tpi / (tpi + fni)), 4)
    p = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    lat = sorted(latencies)
    n = len(records)
    return NLUReport(
        model=model.name, dataset=dataset, n=n,
        intent_accuracy=sum(t == p for t, p in zip(y_true, y_pred)) / n,
        intent_macro_f1=sum(per_intent.values()) / len(per_intent),
        slot_precision=p, slot_recall=rc, slot_f1=_f1(p, rc), exact_frame=exact / n,
        valid_output_rate=valid / n, latency_mean_s=sum(lat) / n,
        latency_p95_s=lat[min(n - 1, math.ceil(0.95 * n) - 1)],
        per_intent_f1=per_intent, errors=errors,
    )


def confusion(records: list[dict], predictions: list[str]) -> dict[str, dict[str, int]]:
    table: dict[str, Counter] = {}
    for rec, pred in zip(records, predictions):
        table.setdefault(rec["intent"], Counter())[pred] += 1
    return {k: dict(v) for k, v in table.items()}
