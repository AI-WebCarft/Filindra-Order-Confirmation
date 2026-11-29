"""Évaluation d'un modèle STT sur un manifest (fichier audio + texte de référence) – §5.2."""

from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Any

from voice_secretary.audio import load_audio
from voice_secretary.evaluation.stt_metrics import normalize_for_wer, number_accuracy, score
from voice_secretary.stt.base import STTModel


def read_manifest(path: str | Path, audio_col: str = "fichier", text_col: str = "texte") -> list[tuple[Path, str]]:
    base = Path(path).resolve().parents[2]          # racine du dépôt (data/audio_eval/manifest.csv)
    with Path(path).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        p = Path(r[audio_col])
        out.append((p if p.is_absolute() else base / p, r[text_col]))
    return out


def evaluate_stt(model: STTModel, items: list[tuple[Path, str]], dataset: str) -> dict[str, Any]:
    refs, hyps, audio_s, compute_s, examples = [], [], 0.0, 0.0, []
    for path, ref in items:
        audio, sr = load_audio(path)
        t0 = time.perf_counter()
        hyp = model.transcribe(audio, sr).text
        compute_s += time.perf_counter() - t0
        audio_s += audio.size / sr
        refs.append(ref)
        hyps.append(hyp)
        if normalize_for_wer(ref) != normalize_for_wer(hyp) and len(examples) < 20:
            examples.append({"reference": ref, "transcription": hyp})
    s = score(refs, hyps)
    return {"modele": model.name, "jeu": dataset, "n": s.n, "wer": s.wer, "cer": s.cer,
            "exactitude_nombres": number_accuracy(refs, hyps), "rtf": compute_s / max(audio_s, 1e-9),
            "duree_audio_s": round(audio_s, 1), "erreurs_exemples": examples}
