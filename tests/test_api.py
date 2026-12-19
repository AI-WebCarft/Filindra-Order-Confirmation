"""API locale (app/api) : faux modèles UNIQUEMENT ici ; politique, commandes et journal sont les vrais."""

import io
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from agent.conversation import Conversation  # noqa: E402
from agent.voice import VoiceService  # noqa: E402
from api import calls as calls_module, create_app  # noqa: E402
from tests.test_pipeline_service import make_service  # noqa: E402

LOCAL = "http://127.0.0.1:7860"
IDENTITY = "commande 1042, Sara Benali, 20250"


def wav(seconds=0.5, sr=16000) -> bytes:
    out = io.BytesIO()
    sf.write(out, 0.1 * np.sin(np.arange(int(seconds * sr)) / 10).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return out.getvalue()


class Api:
    def __init__(self, client, service):
        self.client, self.service, self.calls = client, service, client.app.state.calls

    def events(self, response):
        assert response.status_code == 200, response.text
        return [json.loads(line) for line in response.text.splitlines()]

    def start(self, **models):
        events = self.events(self.client.post("/api/sessions", json=models))
        return events[0].get("id"), events

    def say(self, sid, text):
        return self.events(self.client.post(f"/api/sessions/{sid}/text", json={"text": text}))

    def speak(self, sid, data, heard=True):
        return self.events(self.client.post(f"/api/sessions/{sid}/audio?heard={str(heard).lower()}", content=data,
                                            headers={"content-type": "audio/wav"}))


@pytest.fixture
def make_api(tmp_path):
    opened = []

    def make(**kwargs):
        base, _ = make_service(tmp_path, **kwargs)
        service = VoiceService(base.config, base._factory, available_gb=lambda: 100.0)
        client = TestClient(create_app(service), base_url=LOCAL)
        client.__enter__()
        opened.append(client)
        return Api(client, service)

    yield make
    for client in opened:
        client.__exit__(None, None, None)


@pytest.fixture
def api(make_api):
    return make_api()


def kinds(events):
    return [e["type"] + (":" + e["stage"] if e["type"] == "stage" else "") for e in events if e["type"] != "audio"]


# ---------------------------------------------------------------------- conversation
def test_full_cancellation_by_text(api):
    sid, events = api.start()
    assert kinds(events) == ["session", "reply", "stage:speaking", "done"]
    assert events[-1]["view"]["customer"] is None and events[-1]["view"]["order"] is None

    events = api.say(sid, "je veux annuler")
    assert kinds(events) == ["stage:understanding", "proposal", "decision", "reply", "stage:speaking", "card", "done"]
    assert events[2]["kind"] == "demander_identite"

    view = api.say(sid, IDENTITY)[-1]["view"]
    assert view["customer"] == "Sara Benali" and view["order"]["status"] == "en_attente"
    assert view["security"]["action_en_attente"]["action"] == "annuler" and view["audit"] == []

    events = api.say(sid, "oui")
    assert events[2]["kind"] == "action_executee"
    view = events[-1]["view"]
    assert view["order"]["status"] == "annulee" and len(view["audit"]) == 1 and view["executed"] is True


def test_nothing_is_written_without_confirmation(api):
    sid, _ = api.start()
    api.say(sid, "je veux annuler")
    api.say(sid, IDENTITY)
    view = api.say(sid, "je ne sais pas")[-1]["view"]
    assert view["order"]["status"] == "en_attente" and view["audit"] == []


def test_card_says_only_what_the_server_knows(api):
    sid, _ = api.start()
    cards = lambda text: next(e["card"] for e in api.say(sid, text) if e["type"] == "card")  # noqa: E731
    first = cards("je veux annuler la commande 1042")
    assert first["request"] == {"action": "annuler", "status": "pending"} and first["order"] == {"id": "1042"}
    assert first["client"] is None and first["status"] is None and first["identity"] == "pending"
    asked = cards(IDENTITY)
    assert asked["request"] == {"action": "annuler", "status": "confirm"} and asked["identity"] == "verified"
    assert asked["order"] == {"id": "1042", "products": ["Casque audio"], "total_cents": 7900}
    assert asked["status"] == "en_attente" and asked["executed"] == []
    done = cards("oui")
    assert done["request"] == {"action": "annuler", "status": "set"} and done["status"] == "annulee"
    assert done["executed"] == ["annuler"]


def test_order_and_name_stay_hidden_before_verification(api):
    sid, _ = api.start()
    body = json.dumps(api.say(sid, "je veux annuler")[-1]["view"])
    assert "Benali" not in body and '"order": null' in body


def test_voice_turn_streams_transcript_and_returns_audio(make_api):
    api = make_api(stt_texts=["je veux annuler la commande 1000 42"])
    sid, _ = api.start()
    events = api.speak(sid, wav())
    assert kinds(events)[:3] == ["stage:transcribing", "transcript", "stage:understanding"]
    assert events[0]["loading"] is True and "1042" in events[1]["text"] and "1000 42" in events[1]["raw"]
    clips = [e for e in events if e["type"] == "audio"]
    assert [c["url"] for c in clips] == events[-1]["view"]["audio_urls"] and len(clips) >= 2
    assert " ".join(c["text"] for c in clips) == events[-1]["view"]["reply"]        # phrase par phrase, dans l'ordre
    reply = api.client.get(clips[0]["url"])
    assert reply.headers["content-type"] == "audio/wav" and reply.headers["cache-control"] == "no-store"
    data, sr = sf.read(io.BytesIO(reply.content))
    assert (len(data), sr) == (800, 16000)


def test_recording_is_never_kept(make_api, monkeypatch):
    api = make_api(stt_texts=["bonjour"])
    seen = []
    original = calls_module.read_audio_file

    def spy(path, limits):
        seen.append(Path(path))
        assert seen[-1].exists()
        return original(path, limits)

    monkeypatch.setattr(calls_module, "read_audio_file", spy)
    sid, _ = api.start()
    assert api.speak(sid, wav())[-1]["type"] == "done"
    assert api.speak(sid, b"pas un son")[-1]["code"] == "audio"
    assert len(seen) == 2 and not any(p.exists() for p in seen)


def test_only_last_replies_are_kept(api):
    sid, events = api.start()
    first = events[-1]["view"]["audio_urls"][0]
    for _ in range(calls_module.KEPT_REPLIES):
        last = api.say(sid, "bonjour")[-1]["view"]["audio_urls"][0]
    assert api.client.get(first).status_code == 404 and api.client.get(last).status_code == 200


def test_tts_failure_keeps_the_text(make_api):
    api = make_api(tts_fail=True)
    _, events = api.start()
    view = events[-1]["view"]
    assert events[-1]["type"] == "done" and view["audio_urls"] == [] and view["reply"] and view["warnings"]


def test_models_change_between_turns(api):
    sid, events = api.start()
    assert events[-1]["view"]["selection"]["nlu"] == "nlu-scratch"
    assert api.client.put(f"/api/sessions/{sid}/models", json={"nlu": "qwen2.5-0.5b"}).status_code == 200
    assert api.say(sid, "bonjour")[0]["model"] == "qwen2.5-0.5b"
    assert api.client.put(f"/api/sessions/{sid}/models", json={"nlu": "../x"}).status_code == 422


# ---------------------------------------------------------------------- erreurs et RAM
def test_memory_guard_is_reported_and_state_unchanged(api):
    sid, _ = api.start()
    api.service.release_all()
    api.service._available = lambda: 0.3
    events = api.say(sid, "je veux annuler")
    assert events[-1]["type"] == "error" and events[-1]["code"] == "memory" and "RAM" in events[-1]["message"]
    assert api.service.loaded() == []
    api.service._available = lambda: 100.0
    assert api.say(sid, "je veux annuler")[2]["kind"] == "demander_identite"      # l'appel continue


def test_models_are_prepared_for_a_voice_call(api):
    api.start(voice=True)
    api.calls._worker.submit(lambda: None).result(10)            # fin de la préparation
    assert [kind for kind, _ in api.service.loaded()] == ["nlu", "tts", "stt"]


def test_heavy_models_alternate_without_enough_memory(make_api):
    api = make_api(stt_texts=["bonjour", "bonjour"])
    sid, _ = api.start()
    heavy = lambda: [k for k in api.service.loaded() if api.service._is_heavy(k)]  # noqa: E731
    api.service._available = lambda: 1.0 if heavy() else 2.0       # pas assez pour un second modèle
    for _ in range(2):
        assert api.speak(sid, wav())[-1]["type"] == "done"
        assert len(heavy()) <= 1


def test_whole_call_by_voice(make_api):
    api = make_api(stt_texts=["je veux annuler", "commande 1000 42, Sara Benali, code postal 20 250", "oui"])
    sid, _ = api.start(voice=True)
    for _ in range(2):
        view = api.speak(sid, wav(3))[-1]["view"]
    assert view["question"] == "confirm" and view["audit"] == []
    view = api.speak(sid, wav())[-1]["view"]
    assert view["order"]["status"] == "annulee" and {"stt_s", "nlu_s", "tts_s", "first_audio_s"} <= set(view["timings"])


def test_voice_yes_is_refused_unless_the_question_was_heard(make_api):
    api = make_api(stt_texts=["oui", "oui"])
    sid, _ = api.start()
    api.say(sid, "je veux annuler")
    api.say(sid, IDENTITY)
    url = f"/api/sessions/{sid}/audio"
    view = api.events(api.client.post(url, content=wav()))[-1]["view"]     # l'interface n'a rien précisé
    assert view["audit"] == [] and view["question"] == "confirm"
    assert len(api.speak(sid, wav())[-1]["view"]["audit"]) == 1


def test_silence_never_reaches_the_models(make_api):
    api = make_api(stt_texts=["oui"])
    sid, _ = api.start()
    api.say(sid, "je veux annuler")
    api.say(sid, IDENTITY)
    out = io.BytesIO()
    sf.write(out, np.zeros(16000, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
    view = api.speak(sid, out.getvalue())[-1]["view"]
    assert view["audit"] == [] and view["security"]["action_en_attente"] and view["transcript"] == ""
    assert "stt" not in [kind for kind, _ in api.service.loaded()] or view["timings"].get("stt_s") is None


def test_unexpected_error_does_not_leak(api, monkeypatch):
    sid, _ = api.start()
    with monkeypatch.context() as m:
        m.setattr(Conversation, "turn", lambda *a: 1 / 0)
        event = api.say(sid, "bonjour")[-1]
    assert event["code"] == "internal" and "division" not in event["message"]
    assert api.say(sid, "bonjour")[-1]["type"] == "done"


@pytest.mark.parametrize("text", ["", "   ", "a" * 1001])
def test_invalid_text_is_refused(api, text):
    sid, _ = api.start()
    response = api.client.post(f"/api/sessions/{sid}/text", json={"text": text})
    assert response.status_code == 422 and set(response.json()) == {"code", "message"}


def test_audio_limits(api):
    sid, _ = api.start()
    url = f"/api/sessions/{sid}/audio"
    assert api.client.post(url, content=b"").status_code == 422
    assert api.client.post(url, content=b"0" * (api.service.audio_limits.max_bytes + 1)).status_code == 413
    assert api.speak(sid, wav(31))[-1]["code"] == "audio"


# ---------------------------------------------------------------------- vie d'un appel
def blocked_turn(api, sid, monkeypatch):
    """Lance un tour qui attend : (fil, événement de déblocage, réponses)."""
    entered, release, out = threading.Event(), threading.Event(), []
    original = Conversation.turn

    def slow(*args):
        entered.set()
        assert release.wait(10)
        return original(*args)

    monkeypatch.setattr(Conversation, "turn", slow)
    thread = threading.Thread(target=lambda: out.append(api.say(sid, "je veux annuler")))
    thread.start()
    assert entered.wait(10)
    return thread, release, out


def test_one_turn_at_a_time(api, monkeypatch):
    sid, _ = api.start()
    thread, release, out = blocked_turn(api, sid, monkeypatch)
    try:
        response = api.client.post(f"/api/sessions/{sid}/text", json={"text": "oui"})
        assert response.status_code == 409 and response.json()["code"] == "busy"
        assert api.client.get(f"/api/sessions/{sid}").json()["busy"] is True
        assert api.client.get("/api/status").status_code == 200          # le reste de l'interface répond toujours
    finally:
        release.set()
        thread.join(10)
    assert out[0][-1]["type"] == "done"


def test_hanging_up_lets_the_turn_finish(api, monkeypatch):
    sid, _ = api.start()
    thread, release, out = blocked_turn(api, sid, monkeypatch)
    try:
        assert api.client.delete(f"/api/sessions/{sid}").status_code == 204
    finally:
        release.set()
        thread.join(10)
    assert out[0][-1]["type"] == "done"
    assert api.client.get(f"/api/sessions/{sid}").status_code == 404 and api.calls.count() == 0


def test_queue_is_bounded(api):
    api.calls._waiting = calls_module.MAX_WAITING
    assert api.client.post("/api/sessions", json={}).status_code == 503
    api.calls._waiting = 0
    assert api.start()[1][-1]["type"] == "done"


def test_state_can_be_read_again_after_a_cut(api):
    sid, _ = api.start()
    view = api.say(sid, "je veux annuler")[-1]["view"]
    assert api.client.get(f"/api/sessions/{sid}").json() == {"id": sid, "busy": False, "view": view}


def test_calls_are_capped_and_expire(api, monkeypatch):
    ids = [api.start()[0] for _ in range(calls_module.MAX_SESSIONS + 1)]
    assert api.calls.count() == calls_module.MAX_SESSIONS
    assert api.client.get(f"/api/sessions/{ids[0]}").status_code == 404
    monkeypatch.setattr(calls_module, "IDLE_SECONDS", 0.05)
    time.sleep(0.1)
    assert api.client.get(f"/api/sessions/{ids[-1]}").status_code == 404 and api.calls.count() == 0


def test_two_calls_do_not_share_anything(api):
    a, b = api.start()[0], api.start()[0]
    api.say(a, "je veux annuler")
    assert api.say(a, IDENTITY)[-1]["view"]["customer"] == "Sara Benali"
    assert api.say(b, "oui")[-1]["view"]["customer"] is None


# ---------------------------------------------------------------------- journal, comparaison, état
def test_journal_matches_the_conversation(api):
    sid, _ = api.start()
    api.say(sid, "je veux annuler")
    api.client.delete(f"/api/sessions/{sid}")
    assert [s["id"] for s in api.client.get("/api/journal").json()] == [sid]
    log = api.client.get(f"/api/journal/{sid}").json()
    assert log["summary"]["tours_client"] == 1 and log["events"][-1]["event"] == "session_end"
    assert len(log["table"]["rows"][0]) == len(log["table"]["headers"])
    brief = api.client.get(f"/api/journal/{sid}", params={"details": False}).json()
    assert len(brief["messages"]) < len(log["messages"])


@pytest.mark.parametrize("name", ["inconnu", "..%2F..%2Fconfigs%2Fconfig", "..%5C..%5CREADME"])
def test_journal_never_builds_a_path(api, name):
    assert api.client.get(f"/api/journal/{name}").status_code == 404


def test_comparison_and_results(api):
    rows = api.client.post("/api/compare", json={"text": "je veux annuler", "models": ["nlu-scratch"]}).json()["rows"]
    assert rows[0]["intention"] == "annuler_commande" and rows[0]["decision_python"] == "demander_identite"
    assert api.client.post("/api/compare", json={"text": "x", "models": ["inconnu"]}).status_code == 422
    tables = api.client.get("/api/results").json()
    assert tables["nlu"]["rows"] and tables["e2e"]["rows"]
    for table in tables.values():
        assert all(len(row) == len(table["headers"]) for row in table["rows"])


def test_status_is_honest_about_models(api):
    status = api.client.get("/api/status").json()
    tts = {m["name"]: m for m in status["models"]["tts"]}
    assert tts["tts-scratch"]["available"] is False
    assert status["presets"]["scratch"]["tts"] == "mms-tts-fra"
    assert "tts" in status["presets"]["scratch"]["substituted"]
    assert tts["mms-tts-fra"]["required_gb"] == 1.3
    assert status["loaded"] == [] and status["limits"]["audio_seconds"] == 30


def test_release_unloads_everything(api):
    api.start()
    assert api.service.loaded()
    assert api.client.post("/api/models/release").json()["loaded"] == [] and api.service.loaded() == []


# ---------------------------------------------------------------------- protection et fichiers
@pytest.mark.parametrize("headers", [{"origin": "https://example.com"}, {"origin": "null"},
                                     {"origin": "http://127.0.0.1:9999"}, {"host": "evil.test:7860"}])
def test_other_sites_are_refused(api, headers):
    assert api.client.get("/api/journal", headers=headers).status_code == 403
    assert api.client.post("/api/sessions", json={}, headers=headers).status_code == 403
    assert api.calls.count() == 0


def test_own_page_is_accepted(api):
    assert api.client.get("/api/status", headers={"origin": LOCAL}).status_code == 200


def test_interface_is_served_safely(api):
    page = api.client.get("/")
    assert page.status_code == 200 and "js/main.js" in page.text
    assert "script-src 'self';" in page.headers["content-security-policy"]
    assert api.client.get("/js/main.js").headers["content-type"].startswith("text/javascript")
    assert api.client.get("/..%2Fserver.py").status_code == 404
    assert api.client.get("/docs").status_code == 404


def test_server_listens_on_this_pc_only():
    code = (ROOT / "app" / "server.py").read_text(encoding="utf-8")
    assert 'HOST, PORT = "127.0.0.1", 7860' in code and "0.0.0.0" not in code
