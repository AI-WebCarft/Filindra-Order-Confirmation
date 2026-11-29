"""Plan B STT – étape 1 de la sélection MLS French (§4.2 b) : MÉTADONNÉES UNIQUEMENT.

Lit `metainfo.txt` (0,7 Mo de texte, révision figée du dépôt) et choisit, pour chaque locuteur
du train, des unités (locuteur, livre) mélangées avec la graine 42 jusqu'au plafond de minutes.
Aucun audio n'est téléchargé ici. L'extraction exacte (plafond appliqué sur les `audio_duration`
réelles) se fait ensuite sur Colab : notebooks/03_stt_data_prep.ipynb.

Remarque vérifiée : dans les fichiers Parquet de Hugging Face, la colonne `chapter_id` contient
l'identifiant de LIVRE (`BOOK ID` de metainfo.txt) – ex. locuteur 10065, chapter_id 10039.
L'unité de sélection est donc (speaker_id, chapter_id = livre).

Usage : .venv\\Scripts\\python.exe tools\\mls_select_plan_b.py [--cap-min 45]
Sorties : data/manifests/mls_plan_b/selection_config.json, chapitres_retenus.csv
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import urllib.request
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "facebook/multilingual_librispeech"
REVISION = "2e83e61823b4c47dcbcb1980bb88601274127609"   # révision figée (§4.2 c)
METAINFO_URL = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/data/mls_french/metainfo.txt"
CACHE = ROOT / "data" / "cache" / "mls_metainfo.txt"   # non versionné
OUT = ROOT / "data" / "manifests" / "mls_plan_b"
SEED = 42


def fetch_metainfo() -> bytes:
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(METAINFO_URL, headers={"User-Agent": "voice-secretary-metadata"})
        with urllib.request.urlopen(req, timeout=60) as r:
            CACHE.write_bytes(r.read())
    return CACHE.read_bytes()


def parse(raw: bytes) -> list[dict]:
    rows = []
    for line in raw.decode("utf-8").splitlines()[1:]:
        cols = [c.strip() for c in line.split("|")]
        if len(cols) < 7:
            continue
        rows.append({"speaker_id": cols[0], "gender": cols[1], "partition": cols[2],
                     "minutes": float(cols[3]), "book_id": cols[4], "title": cols[5], "chapter": cols[6]})
    return rows


def select(rows: list[dict], cap_min: float, seed: int = SEED) -> list[dict]:
    """Unités (locuteur, livre) retenues, avec l'indicateur « unité de bord » (celle qui atteint le plafond)."""
    units: dict[tuple[str, str], dict] = {}
    for r in rows:
        if r["partition"] != "train":
            continue
        key = (r["speaker_id"], r["book_id"])
        u = units.setdefault(key, {"speaker_id": r["speaker_id"], "chapter_id": r["book_id"],
                                   "gender": r["gender"], "title": r["title"], "minutes": 0.0, "chapitres": 0})
        u["minutes"] += r["minutes"]
        u["chapitres"] += 1
    by_speaker: dict[str, list[dict]] = defaultdict(list)
    for (spk, _), u in sorted(units.items()):
        by_speaker[spk].append(u)

    rng = random.Random(seed)
    selected = []
    for spk in sorted(by_speaker, key=int):
        books = by_speaker[spk]
        rng.shuffle(books)
        total = 0.0
        for rank, u in enumerate(books):
            if total >= cap_min:
                break
            total += u["minutes"]
            selected.append({**u, "ordre_tirage": rank, "unite_de_bord": total >= cap_min,
                             "minutes": round(u["minutes"], 3)})
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cap-min", type=float, default=45.0, help="plafond par locuteur (minutes)")
    args = parser.parse_args()

    raw = fetch_metainfo()
    rows = parse(raw)
    selected = select(rows, args.cap_min)
    speakers = {u["speaker_id"] for u in selected}
    per_speaker = defaultdict(float)
    for u in selected:
        per_speaker[u["speaker_id"]] += u["minutes"]
    capped_estimate = sum(min(m, args.cap_min) for m in per_speaker.values()) / 60

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "chapitres_retenus.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["speaker_id", "chapter_id", "gender", "minutes", "chapitres",
                                          "ordre_tirage", "unite_de_bord", "title"])
        w.writeheader()
        w.writerows(selected)
    config = {
        "seed": SEED,
        "plafond_minutes_par_locuteur": args.cap_min,
        "depot": REPO,
        "revision": REVISION,
        "config": "french",
        "split": "train",
        "metainfo_sha256": hashlib.sha256(raw).hexdigest(),
        "unite_de_selection": "(speaker_id, chapter_id) – chapter_id = BOOK ID de metainfo.txt",
        "script": "tools/mls_select_plan_b.py",
        "regle_plafond": ("unités mélangées (graine 42) prises jusqu'à atteindre le plafond, unité de bord incluse ; "
                          "plafond appliqué ensuite EXACTEMENT sur les audio_duration réelles (notebook 03)"),
        "locuteurs": len(speakers),
        "locuteurs_par_genre": {g: len({u['speaker_id'] for u in selected if u['gender'] == g}) for g in ("F", "M")},
        "unites_retenues": len(selected),
        "minutes_metainfo_candidates": round(sum(u["minutes"] for u in selected), 1),
        "heures_estimees_apres_plafond": round(capped_estimate, 1),
    }
    (OUT / "selection_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    print(json.dumps(config, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
