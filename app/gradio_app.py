"""Interface Gradio d'AI Voice Secretary (étape 3 – v1).

Lancer :  .venv\\Scripts\\python.exe app\\gradio_app.py    puis ouvrir http://127.0.0.1:7860
L'application tourne en local uniquement (aucun partage public).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # avant tout import de torch
    os.environ.setdefault(_var, "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # modèles déjà en cache : aucune requête réseau en démo
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # paquet ui/ (interface seulement)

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
from voice_secretary.resources import AudioRejected, InsufficientMemory, available_gb, process_rss_gb  # noqa: E402
from voice_secretary.service import Selection, VoiceSecretaryService  # noqa: E402
from ui import LIVE_HTML, ORB_HTML, read as read_ui  # noqa: E402
from ui.render import merge_card, render_card, render_transcript  # noqa: E402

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

### Interface
Animation de l'orbe recréée en CSS, inspirée de *Ai Agent Animation* de Lalit (Dribbble) ; aucun fichier de
l'auteur n'est utilisé.
"""


CARDS: dict[str, dict] = {}       # mémoire de la carte « Demande en cours », par session (interface seulement)


def _outputs(view: dict):
    for w in view["warnings"]:
        gr.Warning(w)
    sid = view.get("session_id", "")
    CARDS[sid] = card = merge_card(CARDS.get(sid), view)
    return (
        view["history"], view["audio"], view["transcript"], view["proposal"], view["decision"],
        view["security"], view["order"], view["audit"], view["timings"],
        render_card(view, card), render_transcript(view["history"]),
    )


def _selection(stt, nlu, tts, mode):
    return Selection(stt=stt, nlu=nlu, tts=tts, reply_mode=mode)


def ram_status() -> str:
    loaded = ", ".join(n for _, n in service.loaded()) or "aucun"
    return (f"RAM libre : **{available_gb():.1f} Go** · application : {process_rss_gb():.1f} Go · "
            f"modèles chargés : {loaded}")


def _guard(fn, *args):
    """Refus propre : un manque de RAM ou un audio refusé devient un message, jamais un blocage."""
    try:
        return fn(*args)
    except (InsufficientMemory, AudioRejected) as exc:
        raise gr.Error(str(exc)) from exc


def free_models():
    service.release_all()
    return ram_status()


def new_conversation(stt, nlu, tts, mode):
    session = service.new_session()
    view = _guard(service.start, session, _selection(stt, nlu, tts, mode))
    return (session, *_outputs(view), ram_status())


def on_audio(session, audio, stt, nlu, tts, mode):
    if session is None:
        raise gr.Error("Cliquez d'abord sur « Nouvelle conversation ».")
    if audio is None:
        raise gr.Error("Enregistrez ou chargez un message vocal.")
    try:
        view = service.handle_audio_file(session, audio, _selection(stt, nlu, tts, mode))
    except (ValueError, InsufficientMemory) as exc:
        raise gr.Error(str(exc)) from exc
    return (session, *_outputs(view), None, ram_status())


def on_text(session, text, stt, nlu, tts, mode):
    if session is None:
        raise gr.Error("Cliquez d'abord sur « Nouvelle conversation ».")
    if not (text or "").strip():
        raise gr.Error("Écrivez un message.")
    view = _guard(service.handle_text, session, text.strip(), _selection(stt, nlu, tts, mode))
    return (session, *_outputs(view), "", ram_status())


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
    for r in _guard(service.compare_nlu, text.strip(), models):
        remark = r.get("erreur") or r.get("avertissement") or ""
        rows.append([r.get("modele"), r.get("intention"), json.dumps(r.get("slots", {}), ensure_ascii=False),
                     None if r.get("confiance") is None else round(r["confiance"], 3), r.get("decision_python"),
                     r.get("latence_s"), remark])
    return rows, ram_status()


def load_results():
    return nlu_table(RESULTS_DIR), e2e_table(RESULTS_DIR), stt_table(RESULTS_DIR)


def build() -> gr.Blocks:
    # Fichiers temporaires de Gradio (audio reçu et produit) supprimés après une heure
    with gr.Blocks(title="AI Voice Secretary", delete_cache=(1800, 3600)) as demo:
        session = gr.State(None)
        gr.Markdown("# AI Voice Secretary\nAssistante vocale pour vos commandes – démonstration (données fictives)",
                    elem_classes="vs-title")

        with gr.Tab("Assistante"):
            with gr.Row(elem_classes="vs-main", equal_height=False):
                with gr.Column(scale=1, min_width=290, elem_classes="vs-left"):
                    card_html = gr.HTML(render_card(None), elem_id="vs-card")
                    status = gr.Markdown(ram_status(), elem_classes="vs-status")
                    with gr.Accordion("Réglages", open=False, elem_classes="vs-panel"):
                        stt = gr.Dropdown(service.model_choices("stt"), value=cfg.stt_model,
                                          label="STT (parole → texte)")
                        nlu = gr.Dropdown(service.model_choices("nlu"), value=cfg.nlu_model, label="Compréhension")
                        tts = gr.Dropdown(service.model_choices("tts"), value=cfg.tts_model,
                                          label="TTS (texte → parole)")
                        mode = gr.Radio([("Gabarits (A1 / B)", "templates"), ("Génératif (A2)", "generative")],
                                        value="templates", label="Formulation des réponses")
                    with gr.Accordion("Détails techniques", open=False, elem_classes="vs-panel"):
                        transcript = gr.Textbox(label="1. Transcription (STT)", interactive=False)
                        proposal = gr.JSON(label="2. Proposition du modèle (intention + slots)")
                        decision = gr.JSON(label="3. Décision de la politique Python")
                        security = gr.JSON(label="Sécurité : identité, action en attente")
                        order = gr.JSON(label="4. Commande en cours (après vérification)")
                        timings = gr.JSON(label="Temps de calcul (s)")
                        audit = gr.JSON(label="Journal d'audit des modifications (base de cette conversation)")
                        chat = gr.Chatbot(label="Conversation complète", height=320)
                with gr.Column(scale=3, elem_classes="vs-call"):
                    with gr.Row(elem_classes="vs-call-top"):
                        start_btn = gr.Button("Nouvel appel", elem_classes="vs-pill", size="sm", scale=0)
                        free_btn = gr.Button("✕ Terminer l'appel", elem_classes="vs-pill", size="sm", scale=0)
                        gr.HTML(LIVE_HTML, elem_classes="vs-live-box")
                    gr.HTML(ORB_HTML, elem_id="vs-orb-box")
                    transcript_html = gr.HTML(render_transcript([]), elem_id="vs-transcript")
                    reply_audio = gr.Audio(label="Réponse vocale", autoplay=True, interactive=False,
                                           elem_id="vs-reply")
                    # type="filepath" et format=None : Gradio ne décode rien ; l'en-tête est contrôlé avant
                    mic = gr.Audio(sources=["microphone", "upload"], type="filepath", format=None, elem_id="vs-mic",
                                   label=f"Message vocal ({cfg.max_input_seconds:.0f} s, "
                                         f"{service.settings.max_upload_mb:.0f} Mo max ; WAV, FLAC, OGG, MP3)")
                    audio_btn = gr.Button("Envoyer le message vocal", variant="primary")
                    with gr.Row(elem_classes="vs-input"):
                        text_in = gr.Textbox(show_label=False, placeholder="… ou écrire : je voudrais annuler ma commande",
                                             scale=5, container=False)
                        text_btn = gr.Button("Envoyer", scale=1, elem_classes="vs-send")

        with gr.Tab("Journal") as journal_tab, gr.Column(elem_classes="vs-panel"):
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

        with gr.Tab("Comparaison"), gr.Column(elem_classes="vs-panel"):
            gr.Markdown("### Comparer les modèles de compréhension sur une phrase\n"
                        "Chaque modèle reçoit la même phrase sur une session neuve. On voit ce qu'il **propose** "
                        "et ce que la politique Python **déciderait**. Rien n'est modifié.")
            with gr.Row():
                cmp_text = gr.Textbox(label="Phrase du client", scale=4,
                                      value="je veux annuler la commande 1042, Sara Benali, code postal 20250")
                cmp_models = gr.CheckboxGroup([n for _, n in service.model_choices("nlu")],
                                              value=[cfg.nlu_model], label="Modèles")
            gr.Markdown("Les modèles sont chargés **l'un après l'autre** ; Qwen (≈ 2,4 Go) est déchargé "
                        "aussitôt après. Si la RAM libre ne suffit pas, il est refusé proprement.")
            cmp_btn = gr.Button("Comparer", variant="primary")
            cmp_status = gr.Markdown()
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

        with gr.Tab("À propos"), gr.Column(elem_classes="vs-panel"):
            gr.Markdown(ABOUT)

        cmp_btn.click(compare, [cmp_text, cmp_models], [cmp_out, cmp_status])
        refresh_res.click(load_results, None, [nlu_res, e2e_res, stt_res])
        demo.load(load_results, None, [nlu_res, e2e_res, stt_res])

        log_outs = [log_summary, log_chat, log_table, log_raw]
        refresh_btn.click(lambda: gr.Dropdown(choices=_session_choices()), None, log_choice)
        journal_tab.select(lambda: gr.Dropdown(choices=_session_choices()), None, log_choice)   # sessions récentes
        log_choice.change(show_log, [log_choice, details], log_outs)
        details.change(show_log, [log_choice, details], log_outs)
        auto_box.change(lambda on: gr.Timer(active=on), auto_box, auto)
        auto.tick(show_log, [log_choice, details], log_outs)

        selectors = [stt, nlu, tts, mode]
        outs = [chat, reply_audio, transcript, proposal, decision, security, order, audit, timings,
                card_html, transcript_html]
        orb = {s: f"() => window.vsOrb && window.vsOrb.{s}" for s in ("afterReply()", "startCall()", "endCall()")}
        thinking = "() => window.vsOrb && window.vsOrb.set('thinking')"
        failed = "() => window.vsOrb && window.vsOrb.set('error')"

        start_btn.click(None, None, None, js=orb["startCall()"])
        start_btn.click(new_conversation, selectors, [session, *outs, status]) \
            .success(None, None, None, js=orb["afterReply()"]).failure(None, None, None, js=failed)
        for trigger, fn, inputs, extra in ((audio_btn.click, on_audio, [session, mic, *selectors], mic),
                                           (text_btn.click, on_text, [session, text_in, *selectors], text_in),
                                           (text_in.submit, on_text, [session, text_in, *selectors], text_in)):
            trigger(None, None, None, js=thinking)
            trigger(fn, inputs, [session, *outs, extra, status]) \
                .success(None, None, None, js=orb["afterReply()"]).failure(None, None, None, js=failed)
        free_btn.click(free_models, None, status).then(None, None, None, js=orb["endCall()"])
        mic.start_recording(None, None, None, js="() => window.vsOrb && window.vsOrb.set('listening')")
        mic.stop_recording(None, None, None, js="() => window.vsOrb && window.vsOrb.set('idle')")
    return demo


if __name__ == "__main__":
    # Une seule requête à la fois ; taille des fichiers reçus limitée par le serveur
    build().queue(default_concurrency_limit=1, max_size=4).launch(
        server_name="127.0.0.1", share=False, max_file_size=f"{service.settings.max_upload_mb:.0f}mb",
        css=read_ui("theme.css"), js=read_ui("call.js"))
