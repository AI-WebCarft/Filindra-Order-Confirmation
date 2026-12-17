"""Visualiseur de journaux : on produit un vrai journal via le service (modèles simulés) puis on le relit."""

import json

from tests.test_pipeline_service import SEL, make_service
from voice_secretary.log_viewer import (
    OUTLIER_LATENCY_S,
    conversation_messages,
    list_sessions,
    load_session,
    summarize,
    turns_table,
)


def _run_reference(tmp_path):
    svc, _ = make_service(tmp_path, ["je veux annuler", "commande 1000 42 Sara Benali 20 250", "oui"])
    s = svc.new_session()
    svc.start(s, SEL)
    import numpy as np
    for _ in range(3):
        svc.handle_audio(s, np.zeros(16000, dtype=np.float32), 16000, SEL)
    return s


def test_reference_session_is_reconstructed(tmp_path):
    s = _run_reference(tmp_path)
    [path] = list_sessions(tmp_path)
    view = load_session(path)
    assert view.session_id == s.state.session_id and view.nlu_model == "qwen2.5-0.5b"   # nom du registre (chargement différé)
    client = [t for t in view.turns if t.client_text]
    assert [t.decision["type"] for t in client] == ["demander_identite", "confirmation_demandee", "action_executee"]
    # le texte normalisé est celui passé au modèle ; le texte brut du STT est conservé
    assert client[1].client_text == "commande 1042 Sara Benali 20250"
    assert client[1].stt["texte"] == "commande 1000 42 Sara Benali 20 250"
    assert client[2].action["order_id"] == 1042
    assert {"stt_s", "nlu_s", "tts_s"} <= set(client[2].latencies)

    summary = summarize(view)
    assert summary["tours_client"] == 3 and summary["actions_executees"] == 1
    assert summary["decisions"]["action_executee"] == 1
    assert summary["intentions"]["annuler_commande"] == 1
    assert set(summary["latence_moyenne_s"]) == {"stt_s", "nlu_s", "tts_s"}


def test_conversation_messages(tmp_path):
    _run_reference(tmp_path)
    view = load_session(list_sessions(tmp_path)[0])
    plain = conversation_messages(view)
    assert plain[0]["role"] == "assistant" and "assistante vocale" in plain[0]["content"]
    assert [m["role"] for m in plain[1:]] == ["user", "assistant"] * 3
    detailed = conversation_messages(view, show_details=True)
    text = "\n".join(m["content"] for m in detailed)
    assert "Python décide **action_executee**" in text and "écriture : annuler sur la commande 1042" in text
    assert "STT brut" in text


def test_turns_table(tmp_path):
    _run_reference(tmp_path)
    rows = turns_table(load_session(list_sessions(tmp_path)[0]))
    assert len(rows) == 3 and rows[2][5] == "annuler #1042"


def test_outlier_latency_excluded_and_corrupted_lines(tmp_path):
    """Cas réel : une mise en veille a produit une « latence TTS » de 3 h."""
    path = tmp_path / "session_x.jsonl"
    events = [
        {"timestamp": "t", "session_id": "x", "turn": 1, "event": "nlu_result",
         "data": {"model": "m", "text": "bonjour", "result": {"intent": "salutation", "slots": {}}, "latency_s": 2.0}},
        {"timestamp": "t", "session_id": "x", "turn": 1, "event": "tts_result",
         "data": {"model": "t", "latency_s": OUTLIER_LATENCY_S * 20, "audio_duration_s": 3}},
    ]
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n{cassé\n", encoding="utf-8")
    summary = summarize(load_session(path))
    assert summary["latence_moyenne_s"] == {"nlu_s": 2.0}
    assert summary["latences_aberrantes_exclues"] == 1
    assert summary["evenements"] == 2


def test_invalid_model_output_visible(tmp_path):
    path = tmp_path / "session_y.jsonl"
    path.write_text(json.dumps({"timestamp": "t", "session_id": "y", "turn": 1, "event": "nlu_result",
                                "data": {"model": "m", "text": "??", "result": None, "error": "pas de JSON",
                                         "latency_s": 1.0}}) + "\n", encoding="utf-8")
    view = load_session(path)
    assert summarize(view)["sorties_modele_invalides"] == 1
    assert "sortie du modèle invalide" in conversation_messages(view, True)[1]["content"]
