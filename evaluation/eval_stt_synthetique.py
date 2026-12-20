"""Compare, sur les MÊMES sons et avec la MÊME normalisation : From Scratch de départ, From Scratch amélioré, Whisper.

    powershell -ExecutionPolicy Bypass -File evaluation\\stt_synthetique\\voix_windows.ps1 -Sortie <dossier>
    .venv\\Scripts\\python.exe evaluation\\eval_stt_synthetique.py --sons <dossier> --jeu evaluation --modeles avant apres
    .venv\\Scripts\\python.exe evaluation\\eval_stt_synthetique.py --sons <dossier> --jeu evaluation --modeles whisper

Voix de SYNTHÈSE (3 voix françaises de Windows), au calme puis avec un bruit de fond de 12 dB : ces chiffres comparent des
décodages, ils ne prédisent pas la qualité avec un vrai client.

Voix RÉELLE : `--voix-reelle L01` lit les mêmes phrases enregistrées par `tools\\record_eval.py --jeu stt`
(data/audio_eval/L01/, jamais versionné) ; résultats dans data/audio_eval/resultats/ (exclu de Git). Un seul modèle est
chargé à la fois ; lancer un modèle par commande sur un PC de 8 Go. Le test final MLS / FLEURS n'est pas utilisé ici.
« Exact » : l'identité lue par l'application dans la transcription est exactement celle qui a été dite.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app")]

import numpy as np  # noqa: E402

from agent.evidence import clean_transcript, identity  # noqa: E402
from agent.voice import NameHints, transcript_problem  # noqa: E402
from voice_secretary import registry, resources  # noqa: E402
from voice_secretary.audio import load_audio, resample  # noqa: E402
from voice_secretary.evaluation.stt_metrics import number_accuracy, score  # noqa: E402
from voice_secretary.text.normalize import fold  # noqa: E402

VOICES = ("Hortense", "Julie", "Paul")
FIELDS = ("numero", "code_postal", "nom")


def sound(folder: Path, voice: str, phrase: str, noisy: bool) -> np.ndarray:
    """Parole seule, marges du micro de l'interface (0,2 s et 0,4 s), bruit de fond reproductible."""
    x, sr = load_audio(folder / f"{voice}_{phrase}.wav")
    x = resample(x, sr, 16000)
    active = np.abs(x) > 1e-3
    x = x[active.argmax():x.size - active[::-1].argmax()]
    y = np.concatenate([np.zeros(3200), x, np.zeros(6400)])
    noise = np.random.default_rng([VOICES.index(voice), int(phrase[1:])]).standard_normal(y.size)
    noise = np.convolve(noise, [1, .9, .8, .6, .4, .2], "same")
    return (y + noise * np.sqrt((x ** 2).mean()) * 10 ** (-(12 if noisy else 35) / 20) / noise.std()).astype(np.float32)


def recorded(code: str, phrase: str) -> np.ndarray | None:
    """Enregistrement réel, tel quel (le micro garde déjà ses silences) ; None si la phrase n'a pas été enregistrée."""
    path = ROOT / "data" / "audio_eval" / code / f"{phrase}.wav"
    if not path.exists():
        return None
    x, sr = load_audio(path)
    return resample(x, sr, 16000).astype(np.float32)


NEGATION = re.compile(r"\b(non|ne|n|pas|plus|jamais)\b")


def negations(refs: list[str], hyps: list[str]) -> str:
    """Phrases négatives dont la négation survit à la transcription : une négation perdue inverse le sens."""
    asked = [(r, h) for r, h in zip(refs, hyps) if NEGATION.search(fold(r))]
    return f"{sum(bool(NEGATION.search(fold(h))) for _, h in asked)}/{len(asked)}"


def load(name: str):
    import torch

    torch.set_num_threads(2)
    registered = "whisper-base" if name == "whisper" else "stt-scratch"
    resources.require_memory(registry.get_spec("stt", registered).ram_gb, 0.8)
    if name == "avant":
        from voice_secretary.stt.scratch_stt import ScratchSTT

        return ScratchSTT(), None
    customers = json.loads((ROOT / "data/orders/orders_seed.json").read_text(encoding="utf-8"))["customers"]
    return registry.create("stt", registered), NameHints(customers)


def evaluate(name: str, rows: list[dict], folder: Path | None, speaker: str | None = None) -> dict:
    import psutil

    before = psutil.Process().memory_info().rss
    t0 = time.perf_counter()
    model, hints = load(name)
    load_s, out = time.perf_counter() - t0, []
    model.transcribe(np.random.default_rng(0).standard_normal(16000).astype(np.float32) * .01, 16000)      # mise en route
    for noisy in ((False,) if speaker else (False, True)):
        for voice in ((speaker,) if speaker else VOICES):
            for r in rows:
                x = recorded(speaker, r["id"]) if speaker else sound(folder, voice, r["id"], noisy)
                if x is None:
                    continue
                asked = tuple(f for f in r["attendu"].split("|") if f)
                t0 = time.perf_counter()
                text = (hints.transcribe(model, x, 16000, asked) if hints else model.transcribe(x, 16000)).text
                seconds = time.perf_counter() - t0
                if transcript_problem(text, x.size / 16000):
                    text = ""                                  # ce que l'application rejette de toute façon
                got = identity(clean_transcript(text), None, list(asked)) if asked else None
                out.append({"id": r["id"], "voix": voice, "bruit": noisy, "reference": r["texte"], "transcription": text,
                            "latence_s": round(seconds, 3), "audio_s": round(x.size / 16000, 2),
                            "lu": dict(zip(FIELDS, ("|".join(got.order), "|".join(got.postal), fold(got.name or ""))))
                            if asked else None})
    rss = (psutil.Process().memory_info().rss - before) / 1e9
    if not out:
        sys.exit("Aucun enregistrement trouvé : lancer d'abord tools\\record_eval.py --jeu stt.")
    truth = {r["id"]: r for r in rows}

    def summary(items: list[dict]) -> dict:
        s = score([o["reference"] for o in items], [o["transcription"] for o in items])
        table = {"n": len(items), "wer": round(s.wer, 3), "cer": round(s.cer, 3),
                 "vides": sum(not o["transcription"] for o in items),
                 "nombres": number_accuracy([o["reference"] for o in items], [o["transcription"] for o in items]),
                 "negations_gardees": negations([o["reference"] for o in items], [o["transcription"] for o in items])}
        for field in FIELDS:
            asked = [o for o in items if truth[o["id"]][field]]
            right = [o for o in asked if o["lu"][field] == fold(truth[o["id"]][field])]
            table[f"{field}_exact"] = f"{len(right)}/{len(asked)}"
            table[f"{field}_faux"] = sum(bool(o["lu"][field]) for o in asked) - len(right)
        return table

    late = sorted(o["latence_s"] for o in out)
    return {"modele": name, "chargement_s": round(load_s, 2), "memoire_go": round(rss, 2),
            "latence_mediane_s": late[len(late) // 2], "latence_p95_s": late[int(len(late) * .95)],
            "rtf": round(sum(late) / sum(o["audio_s"] for o in out), 3),
            "calme": summary([o for o in out if not o["bruit"]]),
            **({} if speaker else {"bruit_12_dB": summary([o for o in out if o["bruit"]])}),
            "phrases": out}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sons", type=Path, help="dossier des voix de synthèse")
    ap.add_argument("--voix-reelle", metavar="CODE", help="code locuteur enregistré (ex. L01) au lieu des voix de synthèse")
    ap.add_argument("--jeu", choices=["reglage", "evaluation"], default="reglage")
    ap.add_argument("--modeles", nargs="+", choices=["avant", "apres", "whisper"], default=["avant", "apres"])
    args = ap.parse_args()
    with (ROOT / "evaluation/stt_synthetique/phrases.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["jeu"] == args.jeu]
    if args.voix_reelle:
        if not re.fullmatch(r"L\d{2}", args.voix_reelle):
            ap.error("code locuteur attendu : L01, L02…")
        args.jeu, rows = "evaluation", [r for r in csv.DictReader((ROOT / "evaluation/stt_synthetique/phrases.csv")
                                                                   .open(encoding="utf-8")) if r["jeu"] == "evaluation"]
    elif args.sons is None:
        ap.error("--sons ou --voix-reelle est obligatoire")
    for name in args.modeles:
        report = {"jeu": args.jeu, **evaluate(name, rows, args.sons, args.voix_reelle)}
        if args.voix_reelle:
            path = ROOT / "data" / "audio_eval" / "resultats" / f"stt_{args.voix_reelle}_{name}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path = ROOT / "evaluation" / "results" / f"stt_synthetique_{args.jeu}_{name}.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "phrases"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
