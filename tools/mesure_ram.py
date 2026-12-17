"""Mesure la RAM d'UN modèle dans un processus isolé : chargement, inférence, déchargement. Refuse si RAM insuffisante.

Usage : .venv\\Scripts\\python.exe tools\\mesure_ram.py <nlu-scratch|whisper-base|mms-tts-fra|qwen2.5-0.5b>
Lancer un modèle à la fois ; refuse proprement si la RAM libre ne suffit pas (aucun risque de saturation).
"""
import gc
import json
import os
import sys
import time

os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1")
import psutil  # noqa: E402

NAME = sys.argv[1]
NEED_GB = {"nlu-scratch": 0.2, "whisper-base": 0.7, "mms-tts-fra": 0.5, "qwen2.5-0.5b": 2.6}[NAME]
MARGIN_GB = 0.8                                   # Windows et les autres applications doivent garder de la marge
proc = psutil.Process()
gb = lambda b: round(b / 1e9, 3)                  # noqa: E731
avail = lambda: psutil.virtual_memory().available  # noqa: E731
rss = lambda: proc.memory_info().rss              # noqa: E731
res = {"modele": NAME, "ram_libre_debut_go": gb(avail())}
if avail() / 1e9 < NEED_GB + MARGIN_GB:
    res["refus"] = f"RAM libre {gb(avail())} Go < {NEED_GB} Go nécessaires + {MARGIN_GB} Go de marge"
    print(json.dumps(res, ensure_ascii=False))
    sys.exit(0)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np  # noqa: E402
import torch  # noqa: E402

torch.set_num_threads(2)
from voice_secretary import registry  # noqa: E402
from voice_secretary.dialogue.state import DialogueState  # noqa: E402

kind = {"nlu-scratch": "nlu", "qwen2.5-0.5b": "nlu", "whisper-base": "stt", "mms-tts-fra": "tts"}[NAME]
res["rss_avant_go"] = gb(rss())
t = time.perf_counter()
m = registry.create(kind, NAME)
res["chargement_s"] = round(time.perf_counter() - t, 2)
res["rss_charge_go"] = gb(rss())
peak = rss()
t = time.perf_counter()
if kind == "nlu":
    for s in ("Je veux annuler ma commande 1042", "Mon nom est Sara Benali, code postal 20250"):
        m.understand(s, DialogueState())
        peak = max(peak, rss())
elif kind == "stt":
    sr = 16000
    y = (0.1 * np.sin(2 * np.pi * 220 * np.arange(5 * sr) / sr)).astype("float32")
    m.transcribe(y, sr)
else:
    m.synthesize("Bonjour, je peux vous aider pour votre commande mille quarante-deux.")
peak = max(peak, rss())
res["inference_s"] = round(time.perf_counter() - t, 2)
res["rss_pic_go"] = gb(peak)
res["cout_modele_go"] = gb(peak - res["rss_avant_go"] * 1e9)
del m
gc.collect()
time.sleep(1)
res["rss_apres_dechargement_go"] = gb(rss())
res["libere_go"] = round(res["rss_pic_go"] - res["rss_apres_dechargement_go"], 3)
res["ram_libre_fin_go"] = gb(avail())
print(json.dumps(res, ensure_ascii=False))
