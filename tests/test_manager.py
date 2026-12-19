"""Gestionnaire de dialogue avec un modèle simulé (aucun téléchargement)."""

import pytest

from tests.conftest import SARA, nlu
from voice_secretary.dialogue import templates
from voice_secretary.dialogue.manager import DialogueManager
from voice_secretary.dialogue.policy import Decision, DecisionKind as K
from voice_secretary.logging_utils import SessionLogger, read_events
from voice_secretary.nlu.base import Intent as I, NLUModel
from voice_secretary.nlu.schema import NLUFormatError
from voice_secretary.orders.models import OrderStatus


class ScriptedNLU(NLUModel):
    """Renvoie des propositions prédéfinies, ou lève une erreur de format."""

    name = "scripted"

    def __init__(self, script):
        super().__init__()
        self.script = list(script)

    def understand(self, text, state):
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class EchoGenerator:
    def __init__(self, out=None, fail=False):
        self.out, self.fail = out, fail

    def generate_reply(self, client_text, reference_reply):
        if self.fail:
            raise RuntimeError("boom")
        return self.out if self.out is not None else "Reformulé : " + reference_reply


def make(policy, script, **kw):
    return DialogueManager(ScriptedNLU(script), policy, **kw)


def test_full_scenario_with_log(policy, state, store, tmp_path):
    log = tmp_path / "s.jsonl"
    m = make(policy, [
        nlu(I.ANNULER_COMMANDE),
        nlu(I.FOURNIR_IDENTITE, **SARA),
        nlu(I.AFFIRMER),
        nlu(I.AFFIRMER),
    ], logger=SessionLogger(log, state.session_id))
    assert m.start(state) == templates.WELCOME
    t1 = m.handle_text("je veux annuler ma commande", state)
    assert t1.decision.kind is K.ASK_IDENTITY and "vérifier votre identité" in t1.reply
    read = m.handle_text("1042, Sara Benali, 20250", state)
    assert read.decision.kind is K.IDENTITY_CHECK and "Sara Benali" in read.reply and "2 0 2 5 0" in read.reply
    t2 = m.handle_text("oui, c'est exact", state)
    assert t2.decision.kind is K.CONFIRMATION_REQUIRED
    assert "Merci, votre identité est vérifiée" in t2.reply and "79,00 €" in t2.reply
    t3 = m.handle_text("oui", state)
    assert t3.decision.kind is K.EXECUTED and "annulée" in t3.reply
    assert store.get_order(1042).status is OrderStatus.ANNULEE

    events = [e["event"] for e in read_events(log)]
    assert events[0] == "session_start"
    assert events.count("nlu_result") == events.count("policy_decision") == 4
    assert events.count("assistant_reply") == 5          # message d'accueil + 4 réponses
    assert events.count("order_action") == 1
    assert [t.role for t in state.history] == ["assistant"] + ["client", "assistant"] * 4


def test_invalid_model_output_asks_rephrase(policy, state, store):
    m = make(policy, [NLUFormatError("pas de JSON")])
    t = m.handle_text("blabla", state)
    assert t.proposal is None and t.decision.kind is K.ASK_REPHRASE
    assert "reformuler" in t.reply and t.error
    assert store.audit_entries() == []


def test_generative_mode_uses_generator(policy, state):
    m = make(policy, [nlu(I.SALUTATION)], reply_mode="generative", reply_generator=EchoGenerator())
    t = m.handle_text("bonjour", state)
    assert t.reply.startswith("Reformulé : ") and t.reference_reply in t.reply
    assert "reply_s" in t.timings


@pytest.mark.parametrize("gen", [EchoGenerator(out="  "), EchoGenerator(fail=True)])
def test_generative_mode_falls_back_to_template(policy, state, gen):
    m = make(policy, [nlu(I.SALUTATION)], reply_mode="generative", reply_generator=gen)
    t = m.handle_text("bonjour", state)
    assert t.reply == t.reference_reply


def test_generative_mode_requires_generator(policy):
    with pytest.raises(ValueError):
        DialogueManager(ScriptedNLU([]), policy, reply_mode="generative")


def test_every_decision_kind_has_a_reply():
    """Chaque type de décision produit une phrase non vide (données minimales)."""
    order = {"order_id": 1, "status": "en_attente", "delivery_slot": "matin", "delivery_address": "1 rue A, 75001 Paris",
             "items": [{"product": "Casque audio", "quantity": 1, "unit_price_cents": 7900, "item_no": 1}],
             "total_cents": 7900}
    data = {
        K.FAQ_ANSWER: {"reponse": "Réponse."}, K.ASK_IDENTITY: {"manquants": ["nom"]},
        K.IDENTITY_CHECK: {"numero_commande": "1042", "nom": "Sara Benali", "code_postal": "20250"},
        K.IDENTITY_FAILED: {"essais_restants": 1}, K.IDENTITY_VERIFIED: {"prenom": "Sara"},
        K.NEED_INFO: {"manquants": ["article"], "articles": ["A", "B"]}, K.ORDER_INFO: {"commande": order},
        K.REFUSED: {"raison": "deja_expediee", "alternative": "retour"},
        K.CONFIRMATION_REQUIRED: {"action": "modifier_creneau", "nouvelle_valeur": "matin", "commande": order},
        K.EXECUTED: {"action": "annuler", "order_id": 1},
    }
    for kind in K:
        assert templates.render(Decision(kind, data.get(kind, {}))).strip()
