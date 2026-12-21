from pathlib import Path

import pytest

from voice_secretary.dialogue.policy import DecisionKind, SecurityPolicy
from voice_secretary.dialogue.state import DialogueState
from voice_secretary.nlu.base import Intent, NLUResult, SlotType
from voice_secretary.orders.faq import FAQ
from voice_secretary.orders.store import OrderStore

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "data" / "orders" / "orders_seed.json"
FAQ_PATH = ROOT / "data" / "faq" / "faq_fr.json"


@pytest.fixture
def store():
    s = OrderStore.from_seed(SEED)  # base SQLite en mémoire, neuve à chaque test
    yield s
    s.close()


@pytest.fixture
def faq():
    return FAQ.from_json(FAQ_PATH)


@pytest.fixture
def policy(store, faq):
    return SecurityPolicy(store, faq)


@pytest.fixture
def state():
    return DialogueState(session_id="test")


def nlu(intent: Intent, **slots: str) -> NLUResult:
    """Fabrique une proposition de modèle : nlu(Intent.ANNULER_COMMANDE, numero_commande="1042")."""
    return NLUResult(intent=intent, slots={SlotType(k): v for k, v in slots.items()}, model_name="test")


class Conversation:
    """Simule les tours : chaque appel ajoute un message client puis passe la proposition à la politique."""

    def __init__(self, policy: SecurityPolicy, state: DialogueState) -> None:
        self.policy, self.state = policy, state

    def say(self, intent: Intent, **slots: str):
        """Le client confirme aussitôt l'identité relue ; `say_once` s'arrête à la relecture."""
        decision = self.say_once(intent, **slots)
        return self.say_once(Intent.AFFIRMER) if decision.kind is DecisionKind.IDENTITY_CHECK else decision

    def say_once(self, intent: Intent, **slots: str):
        self.state.add_turn("client", f"<{intent.value}>")
        decision = self.policy.handle(nlu(intent, **slots), self.state)
        self.state.add_turn("assistant", f"<{decision.kind.value}>")
        return decision


@pytest.fixture
def conv(policy, state):
    return Conversation(policy, state)


SARA = {"numero_commande": "1042", "nom": "Sara Benali", "code_postal": "20250"}


# Tests qui entraînent de petits modèles sur CPU (plusieurs minutes à 100 % du processeur) : sur demande
# seulement (RUN_CPU_TRAIN=1), pour ne pas bloquer le PC de démonstration (docs/RAPPORT_PC.md).
_CPU_TRAIN = {"test_stt_training.py", "test_stt_retrain.py", "test_notebooks_v2_execution.py", "test_stt_data.py", "test_siwis.py", "test_notebook03_execution.py"}
_CPU_TRAIN_TESTS = {"test_overfit_tiny_batch"}


def pytest_collection_modifyitems(config, items):
    import os

    if os.environ.get("RUN_CPU_TRAIN") == "1":
        return
    skip = pytest.mark.skip(reason="entraînement CPU : RUN_CPU_TRAIN=1 pour le lancer")
    for item in items:
        if item.path.name in _CPU_TRAIN or item.name in _CPU_TRAIN_TESTS:
            item.add_marker(skip)
