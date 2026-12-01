"""Écrit la liste de validation STT figée (lecture seule des manifests). Usage : python tools/make_stt_validation.py"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_secretary.data_prep import stt_data as D  # noqa: E402


def build() -> dict:
    man = ROOT / "data" / "manifests"
    mls, fleurs = man / "mls_plan_b", D.read_csv(man / "fleurs" / "fleurs_fr_fr.csv")
    train = [r["transcript"] for r in D.read_csv(mls / "segments_selectionnes.csv")]
    train += [r["transcription"] for r in fleurs if r["split"] == "train"]
    dev = D.read_csv(mls / "dev_manifest.csv")
    excluded = D.leaked_ids(train, dev)
    return {"graine": D.SEED, "mls_dev_exclus": excluded, "mls_dev": D.select_validation(dev, excluded),
            "fleurs_validation": sum(r["split"] == "validation" for r in fleurs)}


if __name__ == "__main__":
    v = build()
    D.VALIDATION_FILE.write_text(json.dumps(v, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(len(v["mls_dev"]), "segments MLS dev ; exclus :", v["mls_dev_exclus"])
