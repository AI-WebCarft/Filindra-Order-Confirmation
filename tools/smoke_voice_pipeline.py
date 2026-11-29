"""Essai bout en bout de la chaîne VOCALE avec les vrais modèles pré-entraînés.

Les phrases du client sont d'abord synthétisées par MMS (faute d'enregistrements),
puis passent par : Whisper → normalisation des nombres → Qwen → politique → gabarits → MMS.

Usage : .venv\\Scripts\\python.exe tools\\smoke_voice_pipeline.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_secretary.service import Selection, VoiceSecretaryService  # noqa: E402

CLIENT = [
    "Bonjour, je voudrais annuler ma commande.",
    "C'est la commande mille quarante-deux, au nom de Sara Benali, code postal vingt mille deux cent cinquante.",
    "Mon code postal est le deux, zéro, deux, cinq, zéro.",
    "Oui, je confirme.",
]

svc = VoiceSecretaryService()
sel = Selection(stt="whisper-base", nlu="qwen2.5-0.5b", tts="mms-tts-fra")
session = svc.new_session()
print("Assistante :", svc.start(session, sel)["reply"])
tts, _ = svc.get_model("tts", "mms-tts-fra")

for sentence in CLIENT:
    audio, sr = tts.synthesize(sentence)          # voix « client » simulée
    view = svc.handle_audio(session, audio, sr, sel)
    print(f"\nClient (dit)        : {sentence}")
    print(f"Whisper             : {view['transcript']}")
    print(f"Modèle              : {view['proposal']}")
    print(f"Décision Python     : {view['decision'].get('type')}")
    print(f"Assistante          : {view['history'][-1]['content']}")
    print(f"Temps (s)           : {view['timings']}")

print("\nStatut final de la commande 1042 :", session.store.get_order(1042).status.value)
print("Entrées d'audit :", len(session.store.audit_entries()))
