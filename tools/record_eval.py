"""Enregistrement du jeu d'évaluation audio de l'équipe (§4.2 f) – page Gradio locale.

Lancer :  .venv\\Scripts\\python.exe tools\\record_eval.py   puis http://127.0.0.1:7861
          .venv\\Scripts\\python.exe tools\\record_eval.py --jeu stt   (36 phrases du banc STT : numéros, codes postaux,
          noms, négations ; mêmes phrases que le banc synthétique, pour comparer votre voix réelle aux voix de synthèse)

- Phrases lues : `data/nlu/test_humain.jsonl` (à écrire par l'équipe) ; à défaut, `test_synth.jsonl`
  avec un avertissement (jeu provisoire).
- Chaque locuteur est désigné par un CODE pseudonyme (ex. L01), jamais par son nom.
- Les WAV (16 kHz mono) vont dans `data/audio_eval/<code>/` ; le manifest `data/audio_eval/manifest.csv`
  contient : code, id de phrase, texte, durée, date. Le consentement écrit est OBLIGATOIRE avant
  d'enregistrer (case à cocher + formulaire docs/consentement_enregistrement.md conservé par l'équipe).
- Les WAV sont exclus de Git par défaut (.gitignore) : leur versionnement demande l'accord explicite
  de chaque personne enregistrée.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr  # noqa: E402

from voice_secretary.audio import resample, save_audio, to_mono_float32  # noqa: E402

AUDIO_DIR = ROOT / "data" / "audio_eval"
MANIFEST = AUDIO_DIR / "manifest.csv"
FIELDS = ["code_locuteur", "phrase_id", "texte", "intention", "duree_s", "fichier", "date"]


def stt_prompts() -> tuple[list[dict], str]:
    """Les 36 phrases « evaluation » du banc STT (evaluation/stt_synthetique/phrases.csv), dans l'ordre."""
    with (ROOT / "evaluation" / "stt_synthetique" / "phrases.csv").open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["jeu"] == "evaluation"]
    return ([{"id": r["id"], "text": r["texte"], "intent": r["attendu"] or "-"} for r in rows],
            "Phrases : banc STT (36 phrases). Mesure ensuite : evaluation\\eval_stt_synthetique.py --voix-reelle <code>.")


def chosen_set(argv: list[str]) -> str:
    """`--jeu stt` ou `--jeu=stt` ; toute autre valeur est refusée au lieu de retomber en silence sur le jeu NLU."""
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--jeu", choices=["nlu", "stt"], default="nlu")
    return ap.parse_known_args(argv)[0].jeu


def load_prompts() -> tuple[list[dict], str]:
    if chosen_set(sys.argv[1:]) == "stt":
        return stt_prompts()
    human = ROOT / "data" / "nlu" / "test_humain.jsonl"
    if human.exists():
        src, note = human, "Phrases : test_humain (jeu définitif)."
    else:
        src = ROOT / "data" / "nlu" / "test_synth.jsonl"
        note = ("⚠️ test_humain.jsonl n'existe pas encore : phrases PROVISOIRES tirées de test_synth. "
                "Pour le jeu définitif, écrire d'abord test_humain (data/nlu/README.md).")
    rows = [json.loads(line) for line in src.read_text(encoding="utf-8").splitlines() if line.strip()]
    random.Random(42).shuffle(rows)
    return rows, note


PROMPTS, NOTE = load_prompts()


def recorded_ids(code: str) -> set[str]:
    if not MANIFEST.exists():
        return set()
    with MANIFEST.open(encoding="utf-8") as f:
        return {r["phrase_id"] for r in csv.DictReader(f) if r["code_locuteur"] == code}


def next_prompt(code: str):
    done = recorded_ids(code)
    for p in PROMPTS:
        if p["id"] not in done:
            return p, len(done)
    return None, len(done)


def prompt_for(code):
    """Phrase à lire pour ce locuteur : (texte affiché, id de la phrase). Id vide : rien à enregistrer."""
    code = (code or "").strip().upper()
    if not re.fullmatch(r"L\d{2}", code):
        return "Saisissez votre code locuteur (L01, L02…) : la phrase à lire s'affichera ici.", ""
    p, n = next_prompt(code)
    if p is None:
        return f"Toutes les phrases sont enregistrées ({n}/{len(PROMPTS)}).", ""
    return (f"**Phrase {n + 1} / {len(PROMPTS)}** ({p['id']}) – lisez naturellement, comme au téléphone :"
            f"\n\n### « {p['text']} »"), p["id"]


def show(code):
    """Nouveau code locuteur : phrase suivante affichée, enregistrement vidé."""
    return (*prompt_for(code), None)


def save(code, consent, phrase_id, audio):
    """En cas de refus : message, et RIEN n'est effacé (l'enregistrement reste là pour être sauvegardé après)."""
    code = (code or "").strip().upper()
    if not consent:
        gr.Warning("Le consentement écrit est obligatoire avant tout enregistrement.")
        return gr.skip(), gr.skip(), gr.skip()
    if not phrase_id:
        gr.Warning("Aucune phrase n'est affichée : saisissez votre code locuteur (L01…) avant d'enregistrer.")
        return (*prompt_for(code), gr.skip())
    if audio is None:
        gr.Warning("Aucun enregistrement : enregistrez la phrase affichée, puis cliquez sur le bouton.")
        return gr.skip(), gr.skip(), gr.skip()
    if phrase_id != prompt_for(code)[1]:
        gr.Warning("La phrase affichée ne correspond plus à ce code locuteur : relisez la phrase affichée maintenant.")
        return (*prompt_for(code), gr.skip())
    sr, data = audio
    signal = resample(to_mono_float32(data), sr, 16000)
    duration = signal.size / 16000
    if duration < 0.5:
        gr.Warning("Enregistrement trop court (moins d'une demi-seconde) : recommencez.")
        return gr.skip(), gr.skip(), gr.skip()
    prompt = next(p for p in PROMPTS if p["id"] == phrase_id)
    path = AUDIO_DIR / code / f"{phrase_id}.wav"
    save_audio(path, signal, 16000)
    new = not MANIFEST.exists()
    with MANIFEST.open("a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"code_locuteur": code, "phrase_id": phrase_id, "texte": prompt["text"],
                    "intention": prompt["intent"], "duree_s": round(duration, 2),
                    "fichier": str(path.relative_to(ROOT)).replace("\\", "/"), "date": date.today().isoformat()})
    gr.Info(f"Phrase {phrase_id} sauvegardée : {path.relative_to(ROOT)} ({duration:.1f} s, 16 kHz mono).")
    return show(code)


with gr.Blocks(title="Enregistrement – jeu d'évaluation") as demo:
    STT = chosen_set(sys.argv[1:]) == "stt"
    gr.Markdown(f"# {'Banc STT : 36 phrases' if STT else 'Jeu d’évaluation audio de l’équipe'}\n{NOTE}\n\n"
                + ("1. Saisissez votre code locuteur : la phrase s'affiche. 2. Enregistrez-la. 3. Cliquez sur le bouton. "
                   if STT else "Objectif : ~150 à 200 phrases, au moins 4 voix différentes. ")
                + "WAV 16 kHz mono, **uniquement pour l'évaluation** (jamais pour l'entraînement).")
    with gr.Row():
        code = gr.Textbox(label="Code locuteur (pseudonyme, ex. L01)", max_lines=1)
        consent = gr.Checkbox(label="J'ai signé le formulaire de consentement (docs/consentement_enregistrement.md)")
    prompt = gr.Markdown()
    phrase_id = gr.Textbox(visible=False)
    mic = gr.Audio(sources=["microphone"], type="numpy", label="Enregistrement")
    btn = gr.Button("Enregistrer et passer à la phrase suivante", variant="primary")
    code.submit(show, code, [prompt, phrase_id, mic])
    code.change(prompt_for, code, [prompt, phrase_id])        # la phrase s'affiche dès que le code est valide
    btn.click(save, [code, consent, phrase_id, mic], [prompt, phrase_id, mic])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7861, share=False)
