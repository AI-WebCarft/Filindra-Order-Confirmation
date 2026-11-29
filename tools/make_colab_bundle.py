"""Construit dist/VoiceSecretary_colab.zip : le dossier à déposer à la racine de « Mon Drive ».

Contenu (quelques centaines de Ko, aucune donnée audio, aucun secret) :
  VoiceSecretary/manifests/   ← copie de data/manifests/ (sélection MLS, corpus NLU…)
  VoiceSecretary/notebooks/   ← 03, 04, 05 (ouverts depuis Drive dans Colab)
  VoiceSecretary/LISEZMOI.txt

Usage : .venv\\Scripts\\python.exe tools\\make_colab_bundle.py
"""

from __future__ import annotations

import hashlib
import zipfile
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "VoiceSecretary_colab.zip"
NOTEBOOKS = ["03_stt_data_prep.ipynb", "04_stt_scratch_train.ipynb", "05_tts_data_prep.ipynb"]

README = """VoiceSecretary – dossier de travail Google Colab ({date})

1. Décompresser ce ZIP sur le PC, puis glisser le dossier « VoiceSecretary » à la racine de « Mon Drive »
   (compte Google dédié au projet, 15 Go libres).
2. Dans Drive : clic droit sur notebooks/03_stt_data_prep.ipynb > Ouvrir avec > Google Colaboratory.
3. Exécution > Tout exécuter. Autoriser l'accès à Google Drive quand Colab le demande.
4. Même chose ensuite pour 05_tts_data_prep.ipynb.
5. NE PAS lancer 04_stt_scratch_train.ipynb (entraînement GPU) : il demande une approbation séparée.

Guide complet : docs/GUIDE_COLAB.md dans le dépôt.
Empreinte du dépôt au moment de l'export : {commit}
"""


def git_commit() -> str:
    head = (ROOT / ".git" / "HEAD").read_text().strip()
    if head.startswith("ref: "):
        ref = ROOT / ".git" / head[5:]
        return ref.read_text().strip()[:7] if ref.exists() else "inconnu"
    return head[:7]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    files: list[tuple[Path, str]] = []
    for p in sorted((ROOT / "data" / "manifests").rglob("*")):
        if p.is_file() and p.name != ".gitkeep":
            files.append((p, f"VoiceSecretary/manifests/{p.relative_to(ROOT / 'data' / 'manifests').as_posix()}"))
    for nb in NOTEBOOKS:
        files.append((ROOT / "notebooks" / nb, f"VoiceSecretary/notebooks/{nb}"))
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for src, arc in files:
            z.write(src, arc)
        z.writestr("VoiceSecretary/LISEZMOI.txt", README.format(date=date.today().isoformat(), commit=git_commit()))
    digest = hashlib.sha256(OUT.read_bytes()).hexdigest()[:16]
    print(f"{OUT} : {len(files) + 1} fichiers, {OUT.stat().st_size / 1024:.0f} Ko, sha256 {digest}…")
    for _, arc in files:
        print("  ", arc)


if __name__ == "__main__":
    main()
