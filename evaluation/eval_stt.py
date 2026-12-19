"""Évaluation STT sur un manifest local (benchmark commun « enregistrements de l'équipe », §5.2).

Usage :
    .venv\\Scripts\\python.exe evaluation\\eval_stt.py --models whisper-base stt-scratch \
        --manifest data\\audio_eval\\manifest.csv --dataset equipe

FLEURS test (autre benchmark commun) est évalué sur Colab (notebook 04, même code de métriques).
Rapports : evaluation/results/stt_<jeu>_<modèle>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_secretary import registry  # noqa: E402
from voice_secretary.evaluation.stt_eval import evaluate_stt, read_manifest  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--manifest", type=Path, default=ROOT / "data" / "audio_eval" / "manifest.csv")
    ap.add_argument("--dataset", default="equipe")
    args = ap.parse_args()
    if not args.manifest.exists():
        sys.exit(f"{args.manifest} introuvable : enregistrer d'abord le jeu de l'équipe (tools/record_eval.py).")
    items = read_manifest(args.manifest)
    out_dir = ROOT / "evaluation" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        report = evaluate_stt(registry.create("stt", name), items, args.dataset)
        (out_dir / f"stt_{args.dataset}_{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n",
                                                                 encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "erreurs_exemples"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
