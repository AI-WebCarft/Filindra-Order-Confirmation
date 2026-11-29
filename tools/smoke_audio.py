"""Vérification rapide des modèles audio pré-entraînés : TTS (MMS) → fichier WAV → STT (Whisper).

Usage : .venv\\Scripts\\python.exe tools\\smoke_audio.py [texte]
Le fichier généré va dans logs/ (non versionné).
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_secretary import registry  # noqa: E402
from voice_secretary.audio import load_audio, save_audio  # noqa: E402

text = " ".join(sys.argv[1:]) or "Bonjour, je voudrais annuler la commande mille quarante-deux, s'il vous plaît."

t = time.perf_counter()
tts = registry.create("tts", "mms-tts-fra")
stt = registry.create("stt", "whisper-base")
print(f"Chargement des modèles : {time.perf_counter() - t:.1f} s")

t = time.perf_counter()
audio, sr = tts.synthesize(text)
print(f"TTS : {audio.size / sr:.1f} s d'audio à {sr} Hz en {time.perf_counter() - t:.1f} s")
out = ROOT / "logs" / "smoke_tts.wav"
save_audio(out, audio, sr)

signal, sr2 = load_audio(out)
t = time.perf_counter()
result = stt.transcribe(signal, sr2)
print(f"STT : {time.perf_counter() - t:.1f} s")
print(f"Texte source   : {text}")
print(f"Transcription  : {result.text}")
