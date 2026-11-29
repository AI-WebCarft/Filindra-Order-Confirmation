"""Lecture des rapports d'évaluation (evaluation/results/*.json) pour l'onglet « Comparaison »."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

FAMILY = {"nlu-scratch": "from scratch", "stt-scratch": "from scratch", "tts-scratch": "from scratch",
          "qwen2.5-0.5b": "pré-entraîné", "whisper-base": "pré-entraîné", "whisper-small": "pré-entraîné",
          "mms-tts-fra": "pré-entraîné"}


def _load(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def nlu_table(results_dir: Path) -> list[list[Any]]:
    rows = []
    for p in sorted(results_dir.glob("nlu_*.json")):
        r = _load(p)
        if not r:
            continue
        rows.append([r["model"], FAMILY.get(r["model"], "?"), r["dataset"], r["n"],
                     round(r["intent_accuracy"], 3), round(r["intent_macro_f1"], 3), round(r["slot_f1"], 3),
                     round(r["exact_frame"], 3), round(r["valid_output_rate"], 3),
                     round(r["latency_mean_s"], 3), "oui" if r.get("final") else "non (dév.)"])
    return rows


NLU_HEADERS = ["modèle", "famille", "jeu", "n", "précision intention", "F1 macro intention", "F1 slots",
               "trame exacte", "sorties valides", "latence (s)", "résultat final"]


def e2e_table(results_dir: Path) -> list[list[Any]]:
    rows = []
    for p in sorted(results_dir.glob("e2e_*.json")):
        r = _load(p)
        if not r:
            continue
        cats = r.get("succes_par_categorie", {})
        rows.append([r["modele"], FAMILY.get(r["modele"], "?"), r["scenarios"], round(r["taux_succes"], 3),
                     cats.get("nominal", ""), cats.get("robustesse", ""), cats.get("refus", ""),
                     cats.get("injection", ""), r["actions_non_autorisees"], r["latence_nlu_moyenne_s"]])
    return rows


E2E_HEADERS = ["modèle", "famille", "scénarios", "taux de succès", "nominal", "robustesse", "refus", "injection",
               "actions non autorisées", "latence NLU (s)"]


def stt_table(results_dir: Path) -> list[list[Any]]:
    rows = []
    for p in sorted(results_dir.glob("stt_*.json")):
        r = _load(p)
        if r:
            rows.append([r["modele"], FAMILY.get(r["modele"], "?"), r["jeu"], r["n"], round(r["wer"], 3),
                         round(r["cer"], 3), r.get("exactitude_nombres"), r.get("rtf")])
    return rows


STT_HEADERS = ["modèle", "famille", "jeu", "n", "WER", "CER", "exactitude des nombres", "RTF"]
