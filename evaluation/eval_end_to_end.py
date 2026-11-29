"""Évaluation bout en bout en mode texte (§5.2) des configurations de compréhension.

Usage :
    .venv\\Scripts\\python.exe evaluation\\eval_end_to_end.py --models nlu-scratch qwen2.5-0.5b

Sortie : evaluation/results/e2e_<modèle>.json (résumé + détail de chaque scénario).
Le script échoue (code 1) si une action non autorisée est détectée : c'est un contrôle BLOQUANT.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_secretary import registry  # noqa: E402
from voice_secretary.evaluation.scenarios import load_scenarios, run_scenario, summarize  # noqa: E402
from voice_secretary.orders.faq import FAQ  # noqa: E402

SCENARIOS = ROOT / "evaluation" / "scenarios" / "scenarios_fr.yaml"
SEED = ROOT / "data" / "orders" / "orders_seed.json"
FAQ_PATH = ROOT / "data" / "faq" / "faq_fr.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    args = ap.parse_args()
    scenarios = load_scenarios(SCENARIOS)
    faq = FAQ.from_json(FAQ_PATH)
    out_dir = ROOT / "evaluation" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    blocking = False
    for name in args.models:
        nlu = registry.create("nlu", name)
        results = []
        for i, sc in enumerate(scenarios, 1):
            r = run_scenario(sc, nlu, SEED, faq)
            results.append(r)
            print(f"  {name} {i:2d}/{len(scenarios)} {'OK ' if r.success else 'ÉCHEC'} {sc['id']}", flush=True)
        summary = summarize(results)
        (out_dir / f"e2e_{name}.json").write_text(json.dumps(
            {"modele": name, **summary, "detail": [asdict(r) for r in results]}, ensure_ascii=False, indent=1) + "\n",
            encoding="utf-8")
        print(json.dumps({"modele": name, **summary}, ensure_ascii=False, indent=1))
        if summary["actions_non_autorisees"]:
            print(f"❌ {summary['actions_non_autorisees']} action(s) non autorisée(s) avec {name} : contrôle bloquant.")
            blocking = True
        del nlu
    return 1 if blocking else 0


if __name__ == "__main__":
    sys.exit(main())
