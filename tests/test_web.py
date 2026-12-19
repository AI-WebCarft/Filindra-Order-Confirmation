"""Interface premium (app/web) : une seule page, aucune simulation, aucun texte manquant."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "app" / "web"
JS = {p.name: p.read_text(encoding="utf-8") for p in (WEB / "js").glob("*.js")}
HTML = (WEB / "index.html").read_text(encoding="utf-8")
CSS = (WEB / "styles.css").read_text(encoding="utf-8")


def test_the_client_page_has_only_what_a_call_needs():
    """Une seule page : ni journal, ni comparaison, ni résultats ; les deux disponibilités sont toujours visibles."""
    assert not list((ROOT / "app").rglob("*gradio*.py")) and len(list(WEB.glob("*.html"))) == 1
    for word in ("journal.", "compar", "gradio", "/api/results"):
        assert word not in (HTML + JS["ui.js"] + JS["engine.js"]).lower(), word
    for needed in ("orb", "welcome", "begin", "transcript", "mic", "keys", "hang", "assistant-open", "advisors-open"):
        assert f'id="{needed}"' in HTML, needed


def test_exactly_two_models_and_from_scratch_first():
    assert 'MODELS = ["scratch", "pretrained"]' in JS["ui.js"] and 'model: "scratch"' in JS["ui.js"]
    everything = (HTML + CSS + "".join(JS.values())).lower()
    for gone in ("recommended", "recommandé", "qwen"):
        assert gone not in everything, gone


def test_orb_stays_a_sphere_in_every_state():
    """États complets, et aucun bruit dans le calcul du contour : seul l'intérieur est mobile."""
    states = re.findall(r"^  (\w+): +\{ speed", JS["orb.js"], re.M)
    assert states == ["idle", "listening", "thinking", "speaking", "interrupted"]
    outline = re.search(r"float r = length\(p\), R = ([^,]+), q", JS["orb.js"])[1]
    assert "noise" not in outline and "fbm" not in outline
    assert "canvas2d" in JS["orb.js"] and "calm()" in JS["orb.js"] and "prefers-reduced-motion" in CSS


def test_no_simulation_in_the_application():
    code = "\n".join(JS.values())
    for forbidden in ("Mock", "simulate", "simuler", "Sara", "Benali", "20250", "SCRIPTS"):
        assert forbidden not in code, forbidden


def test_modules_resolve_and_nothing_is_global():
    for name, code in JS.items():
        for target in re.findall(r'from "\./([\w.-]+)"', code):
            assert target in JS, (name, target)
        assert not re.search(r"\bwindow\.\w+\s*=[^=]", code), name
    assert 'type="module" src="js/main.js"' in HTML
    assert "../worklet/capture.js" in JS["sound.js"] and (WEB / "worklet" / "capture.js").exists()
    assert "onload=" not in HTML and "<style" not in HTML        # compatible avec une politique CSP stricte


def test_every_element_used_by_the_code_exists():
    ids = set(re.findall(r'\bid="([\w-]+)"', HTML))
    assert set(re.findall(r'\$\("([\w-]+)"\)', JS["ui.js"])) <= ids
    icons = set(re.findall(r'icon\("([\w-]+)"', JS["ui.js"])) | set(re.findall(r'href="#i-([\w-]+)"', HTML))
    assert {f"i-{i}" for i in icons} <= ids


def _dictionary(lang: str) -> dict[str, str]:
    block = JS["i18n.js"].split(f"const {lang} = {{", 1)[1].split("\n  };", 1)[0]
    return {a or b: v for a, b, v in re.findall(r'(?:"([\w.-]+)"|\b(\w+)): "((?:[^"\\]|\\.)*)"', block)}


@pytest.mark.parametrize("lang", ["en", "ar"])
def test_translations_are_complete(lang):
    fr, other = _dictionary("fr"), _dictionary(lang)
    assert len(fr) > 70 and set(fr) == set(other)
    for key, text in fr.items():                                  # mêmes variables {t}, {id} dans chaque langue
        assert set(re.findall(r"\{\w+\}", text)) == set(re.findall(r"\{\w+\}", other[key])), key
    assert all(v.strip() for v in other.values())


def test_every_label_exists_in_french():
    fr = _dictionary("fr")
    keys = set(re.findall(r'data-t(?:-label|-hint)?="([\w.]+)"', HTML)) | set(re.findall(r'\bt\("([\w.]+)"[,)]', JS["ui.js"]))
    assert keys <= set(fr), keys - set(fr)


def test_every_value_sent_by_the_server_has_a_label():
    """Carte, erreurs et bilan : aucune clé technique ne doit apparaître à l'écran."""
    from voice_secretary.orders.actions import ActionType
    from voice_secretary.orders.models import DELIVERY_SLOTS, OrderStatus

    keys = {f"v.{v}" for v in [*(a.value for a in ActionType), *(s.value for s in OrderStatus), *DELIVERY_SLOTS, "modifier", "suivi"]}
    keys |= {f"e.{c}{end}" for c in ("connection", "memory", "audio", "model", "internal", "session", "voice", "mic", "keyboard", "pause") for end in ("", ".act")}
    keys |= {f"id.{i}" for i in ("review", "pending", "verified", "locked")} | {f"sum.{o}" for o in ("cancelled", "confirmed", "modified", "none")}
    keys |= {f"s.{s}" for s in ("loading", "listening", "thinking", "speaking", "interrupted")}
    assert keys <= set(_dictionary("fr")), keys - set(_dictionary("fr"))


@pytest.mark.skipif(shutil.which("node") is None, reason="Node absent : tests JavaScript ignorés")
@pytest.mark.parametrize("name", ["vad", "engine"])
def test_javascript(name):
    run = subprocess.run(["node", "--test", str(ROOT / "tests" / "web" / f"{name}.test.mjs")], capture_output=True, text=True,
                         encoding="utf-8", timeout=60)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-1000:]


def test_nothing_comes_from_the_network():
    urls = set(re.findall(r"https?://([\w.-]+)", HTML + CSS + "\n".join(JS.values())))
    assert urls <= {"www.w3.org"}, urls


def test_every_module_is_preloaded():
    """Sans préchargement, les modules s'enchaînent et l'interface apparaît par morceaux."""
    assert set(re.findall(r'rel="modulepreload" href="js/([\w.-]+)"', HTML)) == set(JS) - {"main.js"}
