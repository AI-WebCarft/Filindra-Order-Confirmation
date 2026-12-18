"""Interface (frontend uniquement) : rendu fidèle aux données réelles, échappement, orbe, contrats inchangés."""

import importlib.util
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from ui import LIVE_HTML, ORB_HTML, read  # noqa: E402
from ui.render import merge_card, render_card, render_transcript  # noqa: E402

VIEW = {"proposal": {}, "security": {"client_verifie": None, "echecs_identite": 0, "verrouille": False,
                                     "action_en_attente": None}, "order": None, "executed": False}
ORDER = {"order_id": 1042, "status": "en_attente", "delivery_slot": "matin",
         "items": [{"product": "Casque audio", "quantity": 1}, {"product": "Câble", "quantity": 2}]}


def test_unknown_fields_are_placeholders_not_invented_values():
    html = render_card(VIEW, {})
    assert html.count('class="vs-placeholder"') == 5 and "vs-badge" not in html
    assert render_card(None).count("vs-placeholder") == 5


def test_card_shows_only_real_data():
    view = {**VIEW, "order": ORDER, "security": {**VIEW["security"], "client_verifie": "C001"}}
    html = render_card(view, {"demande": "Annulation de commande"})
    for text in ("Annulation de commande", "n° 1042 · Casque audio +1", "En attente", "matin", "Identité vérifiée"):
        assert text in html
    assert "vs-placeholder" not in html


def test_badges_follow_the_real_state():
    pending = {**VIEW, "security": {**VIEW["security"], "action_en_attente": {"action": "annuler"}}}
    assert "En attente de votre confirmation" in render_card(pending, merge_card(None, pending))
    assert "Action exécutée" in render_card({**VIEW, "executed": True}, {})
    assert "Action exécutée" not in render_card(VIEW, {})
    locked = {**VIEW, "security": {**VIEW["security"], "verrouille": True}}
    assert "Session verrouillée" in render_card(locked, {})
    failures = {**VIEW, "security": {**VIEW["security"], "echecs_identite": 2}}
    assert "Non vérifiée (2 échecs)" in render_card(failures, {})


def test_card_memory_keeps_the_request_across_turns():
    card = merge_card(None, {**VIEW, "proposal": {"intention": "annuler_commande"}})
    card = merge_card(card, {**VIEW, "proposal": {"intention": "affirmer"}, "executed": True})
    assert card == {"demande": "Annulation de commande", "executee": True}
    assert merge_card({}, {**VIEW, "proposal": {"intention": "salutation"}}) == {}


def test_everything_is_escaped():
    evil = "<img src=x onerror=alert(1)>"
    t = render_transcript([{"role": "user", "content": evil}, {"role": "assistant", "content": [{"text": evil}]}])
    assert "<img" not in t and "&lt;img" in t and t.count("vs-line") == 2
    c = render_card({**VIEW, "order": {**ORDER, "delivery_slot": evil, "items": [{"product": evil}]}}, {})
    assert "<img" not in c


def test_transcript_labels_and_limit():
    hist = [{"role": "assistant" if i % 2 else "user", "content": f"m{i}"} for i in range(10)]
    t = render_transcript(hist)
    assert t.count("vs-line") == 6 and "m9" in t and "m3" not in t
    assert "ASSISTANTE" in t and "CLIENT" in t
    assert "Nouvel appel" in render_transcript([])


def test_orb_layers_and_states():
    for cls in ("vs-orb-glow", "vs-orb-ball", "vs-rotor", "vs-core-orange", "vs-core-cream", "vs-rim", "vs-streak",
                "vs-boost", "vs-think", "vs-alert"):
        assert cls in ORB_HTML
    assert 'data-state="idle"' in ORB_HTML and "vs-live-text" in LIVE_HTML
    js = read("call.js")
    for state in ("idle", "listening", "thinking", "speaking", "error"):
        assert f'"{state}"' in js
    assert "visibilitychange" in js and "fetch(" not in js and "XMLHttpRequest" not in js


def test_css_is_light_and_respects_preferences():
    css = read("theme.css")
    assert "@media (prefers-reduced-motion: reduce)" in css and ".vs-paused" in css
    assert len(re.findall(r"animation: vs-[a-z]+ 15s", css)) >= 5            # boucle principale de 15 s
    animated, names = set(), []
    for m in re.finditer(r"@keyframes ([\w-]+)\s*\{", css):
        depth, i = 1, m.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(css[i], 0)
            i += 1
        names.append(m.group(1))
        animated |= set(re.findall(r"([a-z-]+)\s*:", re.sub(r"\([^)]*\)", "", css[m.end():i])))
    assert len(names) >= 10
    assert animated <= {"transform", "opacity"}, animated                     # rien qui force un redessin
    for state in ("listening", "thinking", "speaking", "error"):
        assert f'[data-state="{state}"]' in css


@pytest.fixture(scope="module")
def app():
    spec = importlib.util.spec_from_file_location("gradio_app_ui", ROOT / "app" / "gradio_app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tabs_and_endpoints_unchanged(app, monkeypatch):
    from voice_secretary import registry
    # d'autres tests enregistrent des modèles factices dans le registre global : on ne garde que les vrais
    monkeypatch.setattr(registry, "_SPECS", {k: v for k, v in registry._SPECS.items()
                                             if v.target.startswith("voice_secretary.")})
    demo = app.build()
    labels = [b.label for b in demo.blocks.values() if type(b).__name__ == "Tab"]
    assert labels == ["Assistante", "Journal", "Comparaison", "À propos"]
    names = {d.api_name: len(d.inputs) for d in demo.fns.values() if d.api_name and not str(d.api_name).startswith("lambda")}
    for name, n_inputs in {"new_conversation": 4, "on_audio": 6, "on_text": 6, "compare": 2, "show_log": 2,
                           "free_models": 0, "load_results": 0}.items():
        assert names.get(name) == n_inputs, (name, names)


def test_outputs_add_rendering_without_changing_service_data(app):
    view = {"warnings": [], "history": [{"role": "assistant", "content": "Bonjour"}], "audio": None,
            "transcript": "", "proposal": {}, "decision": {}, "security": VIEW["security"], "order": None,
            "audit": [], "timings": {}, "session_id": "abc"}
    out = app._outputs(view)
    assert out[:9] == (view["history"], None, "", {}, {}, VIEW["security"], None, [], {})
    assert "Demande en cours" in out[9] and "Bonjour" in out[10]
