"""Comparaison des modèles de compréhension (§2.7, §5.2) : même jeu, mêmes métriques, même machine.

Usage :
    .venv\\Scripts\\python.exe evaluation\\eval_nlu.py --models nlu-scratch qwen2.5-0.5b --dataset val
    .venv\\Scripts\\python.exe evaluation\\eval_nlu.py --models nlu-scratch qwen2.5-0.5b --dataset test_synth --final

Règle §5.1 : `val` sert au développement. Les jeux de TEST (`test_synth`, `test_humain`) ne sont
évalués qu'UNE fois pour les résultats finaux : l'option --final est exigée et l'évaluation est
refusée si un rapport final existe déjà pour ce modèle et ce jeu.
Rapports : evaluation/results/nlu_<jeu>_<modèle>.json (versionnés).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_secretary import registry  # noqa: E402
from voice_secretary.evaluation.nlu_metrics import evaluate, load_jsonl  # noqa: E402

DATASETS = {"val": "val.jsonl", "test_synth": "test_synth.jsonl", "test_humain": "test_humain.jsonl"}
RESULTS = ROOT / "evaluation" / "results"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--dataset", choices=list(DATASETS), default="val")
    ap.add_argument("--final", action="store_true", help="évaluation finale sur un jeu de test (une seule fois)")
    ap.add_argument("--limit", type=int, default=None, help="n premières phrases (essais rapides, val uniquement)")
    args = ap.parse_args()

    is_test = args.dataset != "val"
    if is_test and not args.final:
        sys.exit("Jeu de test : ajouter --final (évaluation unique, §5.1).")
    if is_test and args.limit:
        sys.exit("--limit est interdit sur un jeu de test.")
    path = ROOT / "data" / "nlu" / DATASETS[args.dataset]
    if not path.exists():
        sys.exit(f"{path} introuvable (test_humain : à écrire par l'équipe, voir data/nlu/README.md).")
    records = load_jsonl(path)[: args.limit]
    RESULTS.mkdir(parents=True, exist_ok=True)

    for name in args.models:
        out = RESULTS / f"nlu_{args.dataset}_{name}.json"
        if is_test and out.exists():
            sys.exit(f"{out} existe déjà : un jeu de test ne s'évalue qu'une fois (§5.1).")
        model = registry.create("nlu", name)

        def progress(i, n, _name=name):
            if i % 25 == 0 or i == n:
                print(f"  {_name} : {i}/{n}", flush=True)

        t0 = time.time()
        report = evaluate(model, records, args.dataset, progress)
        data = {
            **report.summary(), "erreurs_exemples": report.errors[:30],
            "duree_totale_s": round(time.time() - t0, 1),
            "machine": {"processeur": platform.processor(), "systeme": platform.platform()},
            "limite": args.limit, "final": args.final,
        }
        out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(report.summary(), ensure_ascii=False, indent=1))
        del model


if __name__ == "__main__":
    main()
