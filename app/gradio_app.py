"""Interface Gradio d'AI Voice Secretary (étape 3 – v1).

Lancer :  .venv\\Scripts\\python.exe app\\gradio_app.py    puis ouvrir http://127.0.0.1:7860
L'application tourne en local uniquement (aucun partage public).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import gradio as gr  # noqa: E402

import json  # noqa: E402
from datetime import datetime  # noqa: E402

from voice_secretary.evaluation.reports import (  # noqa: E402
    E2E_HEADERS,
    NLU_HEADERS,
    STT_HEADERS,
    e2e_table,
    nlu_table,
    stt_table,
)

from voice_secretary.log_viewer import (  # noqa: E402
    TABLE_HEADERS,
    conversation_messages,
    list_sessions,
    load_session,
    summarize,
    turns_table,
)
from voice_secretary.service import Selection, VoiceSecretaryService  # noqa: E402

service = VoiceSecretaryService()
cfg = service.config

ABOUT = """
### AI Voice Secretary – projet académique

Assistante vocale **en français** pour gérer des commandes e-commerce **fictives**.

**Chaîne de traitement :** STT → compréhension (le modèle *propose*) → politique de sécurité Python
(*décide* : identité, statut, changement, confirmation explicite) → base de commandes → TTS.
Aucun modèle n'a accès à la base de données.

**Identités de démonstration :** commande `1042`, nom `Sara Benali`, code postal `20250`
(toutes les données sont fictives, régénérables par `tools/generate_orders_seed.py`).

### Données et licences
- **Multilingual LibriSpeech** (Pratap et al., 2020), **FLEURS** (Conneau et al.),
  **SIWIS French Speech Synthesis Database** (Honnet et al., University of Edinburgh, DOI 10.7488/ds/1705) :
  licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Modèles : `openai/whisper-base` (Apache-2.0), `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0),
  `facebook/mms-tts-fra` (**CC-BY-NC 4.0**, usage non commercial).
"""


def _outputs(view: dict):
    for w in view["warnings"]:
        gr.Warning(w)
    return (
        view["history"], view["audio"], view["transcript"], view["proposal"], view["decision"],
        view["security"], view["order"], view["audit"], view["timings"],
    )


def _selection(stt, nlu, tts, mode):
    return Selection(stt=stt, nlu=nlu, tts=tts, reply_mode=mode)


def new_conversation(stt, nlu, tts, mode):
    session = service.new_session()
    view = service.start(session, _selection(stt, nlu, tts, mode))
    return (session, *_outputs(view))


def on_audio(session, audio, stt, nlu, tts, mode):
    if session is None:
        raise gr.Error("Cliquez d'abord sur « Nouvelle conversation ».")
    if audio is None:
        raise gr.Error("Enregistrez ou chargez un message vocal.")
    sr, data = audio
    try:
        view = service.handle_audio(session, data, sr, _selection(stt, nlu, tts, mode))
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    return (session, *_outputs(view), None)


def on_text(session, text, stt, nlu, tts, mode):
    if session is None:
        raise gr.Error("Cliquez d'abord sur « Nouvelle conversation ».")
    if not (text or "").strip():
        raise gr.Error("Écrivez un message.")
    view = service.handle_text(session, text.strip(), _selection(stt, nlu, tts, mode))
    return (session, *_outputs(view), "")


def _session_choices() -> list[tuple[str, str]]:
    out = []
    for p in list_sessions(cfg.logs_dir)[:50]:
        stamp = datetime.fromtimestamp(p.stat().st_mtime).strftime("%d/%m %H:%M:%S")
        out.append((f"{stamp} – {p.stem.removeprefix('session_')}", str(p)))
    return out


def show_log(path, show_details):
    if not path:
        return {}, [], [], []
    session = load_session(path)
    return (summarize(session), conversation_messages(session, show_details),
            turns_table(session), session.raw_events[-200:])


RESULTS_DIR = Path(__file__).resolve().parents[1] / "evaluation" / "results"


def compare(text, models):
    if not (text or "").strip() or not models:
        raise gr.Error("Saisissez une phrase et choisissez au moins un modèle.")
    rows = []
    for r in service.compare_nlu(text.strip(), models):
        remark = r.get("erreur") or r.get("avertissement") or ""
        rows.append([r.get("modele"), r.get("intention"), json.dumps(r.get("slots", {}), ensure_ascii=False),
                     None if r.get("confiance") is None else round(r["confiance"], 3), r.get("decision_python"),
                     r.get("latence_s"), remark])
    return rows


def load_results():
    return nlu_table(RESULTS_DIR), e2e_table(RESULTS_DIR), stt_table(RESULTS_DIR)


def build() -> gr.Blocks:
    with gr.Blocks(title="AI Voice Secretary") as demo:
        session = gr.State(None)
        gr.Markdown("# AI Voice Secretary\nAssistante vocale pour vos commandes – démonstration (données fictives)")

        with gr.Tab("Assistante"):
            with gr.Row():
                stt = gr.Dropdown(service.model_choices("stt"), value=cfg.stt_model, label="STT (parole → texte)")
                nlu = gr.Dropdown(service.model_choices("nlu"), value=cfg.nlu_model, label="Compréhension")
                tts = gr.Dropdown(service.model_choices("tts"), value=cfg.tts_model, label="TTS (texte → parole)")
                mode = gr.Radio([("Gabarits (A1 / B)", "templates"), ("Génératif (A2)", "generative")],
                                value="templates", label="Formulation des réponses")
            start_btn = gr.Button("Nouvelle conversation", variant="primary")

            with gr.Row():
                with gr.Column(scale=3):
                    chat = gr.Chatbot(label="Conversation", height=420)
                    reply_audio = gr.Audio(label="Réponse vocale", autoplay=True, interactive=False)
                    with gr.Row():
                        mic = gr.Audio(sources=["microphone", "upload"], type="numpy",
                                       label="Message vocal (30 s max)")
                    audio_btn = gr.Button("Envoyer le message vocal")
                    with gr.Row():
                        text_in = gr.Textbox(label="… ou écrire", placeholder="Ex. : je voudrais annuler ma commande",
                                             scale=4)
                        text_btn = gr.Button("Envoyer", scale=1)
                with gr.Column(scale=2):
                    transcript = gr.Textbox(label="1. Transcription (STT)", interactive=False)
                    proposal = gr.JSON(label="2. Proposition du modèle (intention + slots)")
                    decision = gr.JSON(label="3. Décision de la politique Python")
                    security = gr.JSON(label="Sécurité : identité, action en attente")
                    order = gr.JSON(label="4. Commande en cours (après vérification)")
                    timings = gr.JSON(label="Temps de calcul (s)")
            audit = gr.JSON(label="Journal d'audit des modifications (base de cette conversation)")

        with gr.Tab("Journal"):
            gr.Markdown("Relecture des journaux de session (`logs/session_*.jsonl`). Le visualiseur lit les "
                        "fichiers et ne modifie rien. Avec les détails, chaque tour montre ce que le **modèle "
                        "a proposé** et ce que **Python a décidé**.")
            with gr.Row():
                log_choice = gr.Dropdown(_session_choices(), label="Session", scale=4)
                refresh_btn = gr.Button("Actualiser la liste", scale=1)
                details = gr.Checkbox(value=True, label="Afficher les détails (proposition / décision / temps)")
            log_summary = gr.JSON(label="Résumé de la session")
            log_chat = gr.Chatbot(label="Conversation rejouée", height=420)
            log_table = gr.Dataframe(headers=TABLE_HEADERS, label="Tours", wrap=True)
            with gr.Accordion("Événements bruts (JSONL)", open=False):
                log_raw = gr.JSON()
            auto = gr.Timer(5.0, active=False)
            auto_box = gr.Checkbox(value=False, label="Rafraîchir automatiquement (5 s)")

        with gr.Tab("Comparaison"):
            gr.Markdown("### Comparer les modèles de compréhension sur une phrase\n"
                        "Chaque modèle reçoit la même phrase sur une session neuve. On voit ce qu'il **propose** "
                        "et ce que la politique Python **déciderait**. Rien n'est modifié.")
            with gr.Row():
                cmp_text = gr.Textbox(label="Phrase du client", scale=4,
                                      value="je veux annuler la commande 1042, Sara Benali, code postal 20250")
                cmp_models = gr.CheckboxGroup([n for _, n in service.model_choices("nlu")],
                                              value=[n for _, n in service.model_choices("nlu")], label="Modèles")
            cmp_btn = gr.Button("Comparer", variant="primary")
            cmp_out = gr.Dataframe(headers=["modèle", "intention", "slots", "confiance", "décision Python",
                                            "latence (s)", "remarque"], wrap=True)
            gr.Markdown("### Résultats des évaluations (`evaluation/results/`)\n"
                        "Les jeux de **test** ne sont évalués qu'une fois (résultats finaux) ; `val` sert au "
                        "développement. Comparaison équitable : mêmes données, mêmes métriques, même machine (§5.2).")
            refresh_res = gr.Button("Actualiser les résultats")
            nlu_res = gr.Dataframe(headers=NLU_HEADERS, label="Compréhension (A1 Qwen vs B scratch)", wrap=True)
            e2e_res = gr.Dataframe(headers=E2E_HEADERS, label="Bout en bout (scénarios scriptés, mode texte)",
                                   wrap=True)
            stt_res = gr.Dataframe(headers=STT_HEADERS, label="STT (benchmarks communs)", wrap=True)

        with gr.Tab("À propos"):
            gr.Markdown(ABOUT)

        cmp_btn.click(compare, [cmp_text, cmp_models], cmp_out)
        refresh_res.click(load_results, None, [nlu_res, e2e_res, stt_res])
        demo.load(load_results, None, [nlu_res, e2e_res, stt_res])

        log_outs = [log_summary, log_chat, log_table, log_raw]
        refresh_btn.click(lambda: gr.Dropdown(choices=_session_choices()), None, log_choice)
        log_choice.change(show_log, [log_choice, details], log_outs)
        details.change(show_log, [log_choice, details], log_outs)
        auto_box.change(lambda on: gr.Timer(active=on), auto_box, auto)
        auto.tick(show_log, [log_choice, details], log_outs)

        selectors = [stt, nlu, tts, mode]
        outs = [chat, reply_audio, transcript, proposal, decision, security, order, audit, timings]
        start_btn.click(new_conversation, selectors, [session, *outs])
        audio_btn.click(on_audio, [session, mic, *selectors], [session, *outs, mic])
        text_btn.click(on_text, [session, text_in, *selectors], [session, *outs, text_in])
        text_in.submit(on_text, [session, text_in, *selectors], [session, *outs, text_in])
    return demo


if __name__ == "__main__":
    build().queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", share=False)
