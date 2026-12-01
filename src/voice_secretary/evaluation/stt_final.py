"""Évaluation finale du STT (§5.2) : test ouvert une seule fois, mêmes conditions pour tous les modèles.

Chaque modèle reçoit les mêmes audios, un par un, par l'interface commune `STTModel.transcribe`, sur la même machine.
Le verrou est écrit AVANT toute lecture du test ; il bloque ensuite tout entraînement et tout autre modèle.
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from voice_secretary.audio import to_mono_float32
from voice_secretary.evaluation.stt_metrics import number_accuracy, score
from voice_secretary.stt.base import STTModel
from voice_secretary.training.stt_train import TEST_LOCK, file_sha256, write_json


class FinalTestRefused(RuntimeError):
    pass


def open_final_test(ckpt: Path, model_dir: Path, result: Path) -> str:
    """Autorise le test final une seule fois. Après une coupure : reprise permise, avec le même modèle uniquement."""
    if result.exists():
        raise FinalTestRefused(f"Le test final a déjà été évalué : {result}")
    try:
        end = json.loads((ckpt / "fin.json").read_text(encoding="utf-8"))
        exported = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        best = json.loads((ckpt / "best.pt.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise FinalTestRefused("Entraînement non terminé ou modèle non exporté") from None
    if end.get("raison") not in ("termine", "budget"):
        raise FinalTestRefused("Entraînement non terminé")
    if not exported.get("sha256") or exported["sha256"] != best.get("sha256") \
            or exported.get("fingerprint") != end.get("fingerprint"):
        raise FinalTestRefused("Le modèle exporté n'est pas le meilleur modèle de cet entraînement")
    model_sha, lock = file_sha256(model_dir / "model.pt"), ckpt / TEST_LOCK
    if lock.exists():
        if json.loads(lock.read_text(encoding="utf-8")).get("modele_sha256") != model_sha:
            raise FinalTestRefused("Le test final a été ouvert avec un autre modèle")
    else:
        write_json(lock, {"modele_sha256": model_sha, "date": time.strftime("%Y-%m-%d %H:%M:%S")})
    return model_sha


def decode(audio: bytes) -> tuple[np.ndarray, int]:
    import soundfile as sf

    data, sr = sf.read(io.BytesIO(audio), always_2d=False)
    return to_mono_float32(data), sr


def transcribe_set(model: STTModel, rows: Sequence[dict], cache: Path, key: str, tick: Callable[[], None] = lambda: None,
                   now: Callable[[], float] = time.perf_counter) -> list[dict]:
    """Transcriptions conservées sur Drive (reprise sans recalcul). Décodage audio exclu du temps mesuré."""
    ident = hashlib.sha256(json.dumps([key, [[r["id"], r["texte"]] for r in rows]]).encode()).hexdigest()
    if cache.exists():
        saved = json.loads(cache.read_text(encoding="utf-8"))
        if saved["identite"] != ident:
            raise FinalTestRefused(f"{cache.name} vient d'un autre modèle ou d'autres données")
        return saved["lignes"]
    model.transcribe(np.zeros(16000, dtype=np.float32), 16000)            # chauffe, hors mesure
    out = []
    for r in rows:
        audio, sr = decode(r["audio"])
        t0 = now()
        hyp = model.transcribe(audio, sr).text
        out.append({"id": r["id"], "reference": r["texte"], "transcription": hyp, "calcul_s": now() - t0,
                    "audio_s": audio.size / sr, "genre": r.get("genre")})
        tick()
    write_json(cache, {"identite": ident, "lignes": out})
    return out


def summarize(lines: list[dict]) -> dict:
    def block(ls: list[dict]) -> dict:
        refs, hyps = [x["reference"] for x in ls], [x["transcription"] for x in ls]
        s = score(refs, hyps)
        audio = sum(x["audio_s"] for x in ls)
        return {"n": len(ls), "wer": s.wer, "cer": s.cer, "exactitude_nombres": number_accuracy(refs, hyps),
                "rtf": sum(x["calcul_s"] for x in ls) / max(audio, 1e-9), "audio_h": audio / 3600}
    groups = sorted({x["genre"] for x in lines if x["genre"]})
    return {**block(lines), "par_genre": {g: block([x for x in lines if x["genre"] == g]) for g in groups}}


def run_final(models: dict[str, Callable[[], STTModel]], sets: dict[str, Sequence[dict]], model_sha: str, cache: Path,
              result: Path, info: dict, tick: Callable[[], None] = lambda: None) -> dict:
    """`sets` : premier jeu = benchmark commun, les autres = complémentaires. Résultat écrit une seule fois, à la fin."""
    names, report = list(sets), {}
    for m, make in models.items():
        model = make()
        for name in names:
            lines = transcribe_set(model, sets[name], cache / f"{m}__{name}.json", f"{m}|{model_sha}|{info}", tick)
            report.setdefault(m, {})[name] = summarize(lines)
    out = {"benchmark_commun": names[0], "complementaires": names[1:], "modele_scratch_sha256": model_sha,
           "conditions": {"un_audio_a_la_fois": True, "decodage": "glouton", "langue": "fr", **info}, "resultats": report}
    if result.exists():
        raise FinalTestRefused("Résultat déjà écrit")
    write_json(result, out)
    return out
