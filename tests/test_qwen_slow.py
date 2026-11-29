"""Tests avec le vrai Qwen2.5-0.5B (lents, ~1 Go de modèle). Désactivés par défaut.

Lancer :  $env:RUN_SLOW="1"; .venv\\Scripts\\python.exe -m pytest tests/test_qwen_slow.py -v
"""

import os

import pytest

from tests.conftest import Conversation  # noqa: F401  (fixtures partagées)
from voice_secretary.dialogue.state import DialogueState
from voice_secretary.nlu.base import Intent, SlotType

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(os.environ.get("RUN_SLOW") != "1", reason="RUN_SLOW=1 pour lancer les tests lents"),
]


@pytest.fixture(scope="module")
def qwen():
    from voice_secretary import registry
    return registry.create("nlu", "qwen2.5-0.5b")


@pytest.mark.parametrize("text,intent,slots", [
    ("je voudrais annuler la commande 1042", Intent.ANNULER_COMMANDE, {SlotType.NUMERO_COMMANDE: "1042"}),
    ("où en est ma commande 1001", Intent.STATUT_COMMANDE, {SlotType.NUMERO_COMMANDE: "1001"}),
    ("merci au revoir", Intent.AU_REVOIR, {}),
])
def test_qwen_basic_intents(qwen, text, intent, slots):
    r = qwen.understand(text, DialogueState())
    assert r.intent is intent
    assert {k: v for k, v in r.slots.items() if k in slots} == slots


def test_prefix_cache_gives_same_output(qwen):
    """Le cache du préfixe ne doit pas changer le résultat (décodage glouton)."""
    from voice_secretary.dialogue.prompts import nlu_user_message

    messages = [*qwen._nlu_prefix, {"role": "user", "content": nlu_user_message("je confirme ma commande 1054", "")}]
    assert qwen._generate(messages, 64, use_prefix=True) == qwen._generate(messages, 64, use_prefix=False)
