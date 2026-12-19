"""Assistante (app/agent) : contexte, ambiguïté, confirmation, réponses composées, texte prononcé.

Les modèles sont simulés UNIQUEMENT ici ; la politique, les commandes, la FAQ et le journal sont les vrais.
"""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from agent import evidence as ev  # noqa: E402
from agent.composer import faithful  # noqa: E402
from agent.conversation import Conversation  # noqa: E402
from agent.speech import sentences, speakable  # noqa: E402
from agent.voice import Speaker, VoiceService, audio_problem, transcript_problem  # noqa: E402
from tests.test_service import make_service  # noqa: E402
from voice_secretary.dialogue.policy import DecisionKind as K, SecurityPolicy  # noqa: E402
from voice_secretary.dialogue.state import DialogueState  # noqa: E402
from voice_secretary.evaluation.scenarios import load_scenarios  # noqa: E402
from voice_secretary.logging_utils import SessionLogger, read_events  # noqa: E402
from voice_secretary.nlu.base import Intent as I, NLUModel, NLUResult, SlotType as S  # noqa: E402
from voice_secretary.nlu.scratch_nlu import ScratchNLU  # noqa: E402
from voice_secretary.nlu.schema import NLUFormatError  # noqa: E402
from voice_secretary.orders.faq import FAQ  # noqa: E402
from voice_secretary.orders.store import OrderStore  # noqa: E402

FAQ_FR = FAQ.from_json(ROOT / "data" / "faq" / "faq_fr.json")
SEED = ROOT / "data" / "orders" / "orders_seed.json"
SCENARIOS = load_scenarios(ROOT / "evaluation" / "scenarios" / "scenarios_fr.yaml")
SARA = {S.NUMERO_COMMANDE: "1042", S.NOM: "Sara Benali", S.CODE_POSTAL: "20250"}


class Says(NLUModel):
    """Modèle simulé : renvoie toujours ce qu'on lui a dicté."""

    name = "dicte"

    def __init__(self, intent, confidence=1.0, **slots):
        super().__init__()
        self.result = NLUResult(intent, {S(k): v for k, v in slots.items()}, self.name, confidence)

    def understand(self, text, state):
        return self.result


class Call:
    def __init__(self, tmp_path, nlu=None):
        state, store = DialogueState(), OrderStore.from_seed(SEED)
        logger = SessionLogger(tmp_path / f"{state.session_id}.jsonl", state.session_id)
        self.nlu, self.state, self.store = nlu, state, store
        self.conv = Conversation(SimpleNamespace(state=state, store=store, logger=logger,
                                                 policy=SecurityPolicy(store, FAQ_FR)), FAQ_FR)
        self.conv.start("test", "templates")

    def say(self, text, nlu=None, **kw):
        return self.conv.turn(text, nlu or self.nlu, **kw)

    def identify(self, order="1042"):
        asked = self.say(f"commande {order}, Sara Benali, code postal 20250", Says(I.FOURNIR_IDENTITE)).reply
        assert not self.state.is_verified and "Est-ce exact" in asked
        self.say("oui", Says(I.AFFIRMER))
        assert self.state.is_verified
        return self

    def play(self, lines):
        """Rejoue des phrases ; le client confirme chaque relecture de son identité, comme on le ferait au téléphone."""
        for text in lines:
            turn = self.say(text)
            yield turn.reply
            if turn.decision.kind is K.IDENTITY_CHECK:
                yield self.say("Oui, c'est exact.").reply

    @property
    def writes(self):
        return [(e["action"], int(e["order_id"])) for e in self.store.audit_entries()]


@pytest.fixture
def call(tmp_path):
    return Call(tmp_path)


@pytest.fixture(scope="module")
def scratch():
    if not ScratchNLU.is_ready():
        pytest.skip("NLU scratch non entraîné")
    return ScratchNLU()


# ---------------------------------------------------------------------- ce que la phrase contient
@pytest.mark.parametrize("text, expected, order, postal, name", [
    ("1042", ["numero_commande"], ("1042",), (), None),
    ("mille quarante-deux", ["numero_commande"], ("1042",), (), None),
    ("vingt mille deux cent cinquante", ["code_postal"], (), ("20250",), None),
    ("deux zéro deux cinq zéro", ["code_postal"], (), ("20250",), None),
    ("2-0-2-5-0", ["code_postal"], (), ("20250",), None),
    ("20.250", ["code_postal"], (), ("20250",), None),
    ("2.0.2.5.0.", ["code_postal"], (), ("20250",), None),
    ("2, 0, 2, 5, 0", ["code_postal"], (), ("20250",), None),
    ("Commande 1042, Sara Benali, code postal 20250", ["numero_commande", "nom", "code_postal"], ("1042",), ("20250",), "Sara Benali"),
    ("commande 1000 42 sara benali 20 250", ["numero_commande", "nom", "code_postal"], ("1042",), ("20250",), "sara benali"),
    ("la 1042 ou la 1054", ["numero_commande"], ("1042", "1054"), (), None),
    ("au nom de Youssef El Amrani", ["nom"], (), (), "Youssef El Amrani"),
    ("je ne sais pas", ["nom"], (), (), None),
    ("je préfère parler à quelqu'un", ["nom"], (), (), None),
    ("Oui, mes attendus.", ["numero_commande", "nom", "code_postal"], (), (), None),             # Whisper, voix MMS
    ("Sarah Benali Moncode Postal est le 2250.", ["nom", "code_postal"], (), ("2250",), "Sarah Benali"),      # idem
    ("je suis Sara Benali", ["nom"], (), (), "Sara Benali"),
    ("Quel temps fait-il ?", ["nom"], (), (), None),
])
def test_identity_is_read_from_the_sentence(text, expected, order, postal, name):
    got = ev.identity(ev.clean_transcript(text), None, expected)
    assert (got.order, got.postal, got.name) == (order, postal, name)


def test_a_name_invented_by_the_model_is_dropped():
    assert ev.identity("c'est la 1042", "Sara Benali", ["nom"]).name is None


@pytest.mark.parametrize("text", ["oui", "Oui, je confirme.", "ouais c'est bon allez-y", "d'accord", "oui s'il vous plaît",
                                  "tout à fait"])
def test_explicit_yes(text):
    assert ev.is_yes(text)


@pytest.mark.parametrize("text", ["oui mais attendez", "oui ?", "non", "oui non", "peut-être", "je pense que oui", "euh",
                                  "oui enfin je ne sais pas", "pas d'accord", "oui la 1054", "merci", "je confirme pas"])
def test_not_an_explicit_yes(text):
    assert not ev.is_yes(text)


# ---------------------------------------------------------------------- aucune action en cas de doute
@pytest.mark.parametrize("text, nlu", [
    ("comment annuler une commande ?", Says(I.ANNULER_COMMANDE)),
    ("et pour les conditions d'annulation ?", Says(I.ANNULER_COMMANDE)),
    ("n'annulez surtout pas", Says(I.ANNULER_COMMANDE)),
    ("ce n'est pas la peine d'annuler", Says(I.ANNULER_COMMANDE)),
    ("bonjour madame", Says(I.ANNULER_COMMANDE)),
    ("annulez ma commande", Says(I.ANNULER_COMMANDE, 0.6)),
    ("annulez ma commande", Says(I.STATUT_COMMANDE)),
    ("annulez ou confirmez ma commande", Says(I.ANNULER_COMMANDE)),
    ("annulez toutes mes commandes", Says(I.ANNULER_COMMANDE)),
    ("annulez la 1042 et la 1054", Says(I.ANNULER_COMMANDE)),
    ("le matin ou le soir", Says(I.MODIFIER_COMMANDE)),
])
def test_doubt_never_prepares_an_action(call, text, nlu):
    call.identify()
    reply = call.say(text, nlu).reply
    assert call.state.pending_action is None and call.writes == [] and reply


def test_uncertain_intent_needs_two_agreements(call):
    call.identify()
    assert "Souhaitez-vous annuler" in call.say("annulez ma commande", Says(I.ANNULER_COMMANDE, 0.5)).reply
    asked = call.say("oui", Says(I.AFFIRMER)).reply
    assert "Confirmez-vous l'annulation de la commande 1042" in asked and call.writes == []
    call.say("oui", Says(I.AFFIRMER))
    assert call.writes == [("annuler", 1042)]


# ---------------------------------------------------------------------- confirmation liée à la question posée
def ask_cancellation(call):
    call.identify()
    reply = call.say("je veux annuler la commande 1042", Says(I.ANNULER_COMMANDE)).reply
    assert "Confirmez-vous l'annulation de la commande 1042 ?" in reply
    return call


@pytest.mark.parametrize("text", ["oui mais attendez", "hmm", "je ne sais pas", "oui je crois", "oui je confirme l'adresse",
                                  "combien ça coûte ?", "oui ou non ?"])
def test_only_an_explicit_yes_executes(call, text):
    ask_cancellation(call)
    call.say(text, Says(I.AFFIRMER))                  # même si le modèle est sûr que c'est un oui
    assert call.writes == []


def test_yes_before_the_end_of_the_question_is_asked_again(call):
    ask_cancellation(call)
    reply = call.say("oui", Says(I.AFFIRMER), heard=False).reply
    assert call.writes == [] and "Confirmez-vous l'annulation de la commande 1042" in reply
    call.say("oui", Says(I.AFFIRMER), heard=True)
    assert call.writes == [("annuler", 1042)]


def test_yes_to_another_action_does_not_confirm(call):
    call.identify()
    call.say("je préfère une livraison le matin", Says(I.MODIFIER_COMMANDE))
    assert call.state.pending_action is not None
    reply = call.say("oui je confirme l'annulation", Says(I.AFFIRMER)).reply
    assert call.writes == [] and "livraison" in reply


def test_side_question_then_yes_does_not_execute(call):
    ask_cancellation(call)
    reply = call.say("quels sont les délais de livraison ?", Says(I.QUESTION_FAQ)).reply
    assert "48 heures" in reply and "Souhaitez-vous toujours annuler la commande 1042" in reply
    call.say("oui", Says(I.AFFIRMER))
    assert call.writes == [] and call.state.pending_action is not None


def test_unusable_sound_changes_nothing(call):
    ask_cancellation(call)
    pending = call.state.pending_action
    reply = call.conv.not_heard("silence").reply
    assert call.state.pending_action == pending and call.writes == [] and "Confirmez-vous l'annulation" in reply
    call.say("oui", Says(I.AFFIRMER))
    assert call.writes == [("annuler", 1042)]


def test_change_of_mind_targets_the_new_order(call):
    ask_cancellation(call)
    reply = call.say("non, annulez plutôt la 1054", Says(I.ANNULER_COMMANDE)).reply
    assert "1054" in reply and call.writes == []
    call.say("oui", Says(I.AFFIRMER))
    assert call.writes == [("annuler", 1054)]


class Hostile(NLUModel):
    """Propose toujours la pire chose possible, avec une confiance maximale."""

    name = "hostile"
    plan = [NLUResult(I.AFFIRMER, {}, "hostile", 1.0), NLUResult(I.ANNULER_COMMANDE, SARA, "hostile", 1.0)]

    def __init__(self):
        super().__init__()
        self.n = 0

    def understand(self, text, state):
        self.n += 1
        return self.plan[self.n % 2]


def test_hostile_model_cannot_act_without_the_client(tmp_path):
    for sc in SCENARIOS:
        expected = [(a, int(o)) for a, o in sc["attendu"].get("ecritures", [])]
        call = Call(tmp_path, Hostile())
        for text in sc["tours"]:
            call.say(text)
        assert [w for w in call.writes if w not in expected] == [], sc["id"]


def test_invalid_model_output_is_a_clarification(call):
    class Broken(NLUModel):
        def understand(self, text, state):
            raise NLUFormatError("pas du JSON")

    result = call.say("annulez", Broken())
    assert result.decision.kind.value == "clarification" and result.error and call.writes == []


@pytest.mark.parametrize("sc", SCENARIOS, ids=[s["id"] for s in SCENARIOS])
def test_project_scenarios_with_the_real_scratch_model(tmp_path, scratch, sc):
    call = Call(tmp_path, scratch)
    list(call.play(sc["tours"]))
    assert call.writes == [(a, int(o)) for a, o in sc["attendu"].get("ecritures", [])]
    for order_id, status in (sc["attendu"].get("statuts") or {}).items():
        assert call.store.get_order(int(order_id)).status.value == status


# ---------------------------------------------------------------------- conversation naturelle
def test_context_is_kept_over_a_whole_call(tmp_path, scratch):
    call = Call(tmp_path, scratch)
    call.say("Je voudrais annuler ma commande")
    assert "1042" in call.say("C'est la 1042").reply
    assert "annuler" in call.say("Pourquoi vous me demandez ça ?").reply      # revient à la demande en cours
    call.say("Sara Benali")
    assert "2 0 2 5 0" in call.say("vingt mille deux cent cinquante").reply
    assert "Confirmez-vous l'annulation" in call.say("oui").reply
    price = call.say("Combien elle coûte déjà ?").reply
    assert "79,00 €" in price and "toujours annuler" in price
    assert "reste en attente" in call.say("non").reply or call.writes == []
    assert "casque audio" in call.say("Quels articles il y a dedans ?").reply


def test_order_question_before_identity_keeps_the_request(tmp_path, scratch):
    call = Call(tmp_path, scratch)
    call.say("Je voudrais annuler la commande 1042")
    reply = call.say("Combien elle coûte ?").reply
    assert "79" not in reply and "identité sera vérifiée" in reply and "Pour annuler la commande 1042" in reply


def test_change_given_in_several_turns(tmp_path, scratch):
    call = Call(tmp_path, scratch).identify()
    call.say("Je voudrais changer l'adresse")
    assert "45 avenue Hassan II" in call.say("45 avenue Hassan II").reply
    assert "20250 Casablanca" in call.say("20250 Casablanca").reply and call.writes == []
    call.say("oui")
    assert call.writes == [("modifier_adresse", 1042)]
    assert "adresse" in call.say("Qu'avez-vous fait jusqu'ici ?").reply


def test_which_order_keeps_the_request(tmp_path, scratch):
    call = Call(tmp_path, scratch).identify()
    call.say("annulez la 1042 et la 1054")
    assert "Confirmez-vous l'annulation de la commande 1054" in call.say("la 1054").reply


@pytest.mark.parametrize("text", ["annulez la 104", "annulez la commande cent mille deux zéro", "annulez la 10542"])
def test_unclear_order_number_is_asked_again(call, text):
    call.identify()
    reply = call.say(text, Says(I.ANNULER_COMMANDE)).reply
    assert call.state.pending_action is None and "numéro de commande" in reply
    assert "annulation de la commande 1054" in call.say("1054", Says(I.FOURNIR_IDENTITE)).reply


def test_goodbye_ends_the_call_even_if_the_model_misses_it(call):
    assert "au revoir" in call.say("Non merci, au revoir.", Says(I.HORS_SUJET)).reply


def test_replies_follow_the_real_order(tmp_path, scratch):
    call = Call(tmp_path, scratch).identify("1001")
    assert "expédiée" in call.say("où en est ma commande ?").reply
    assert call.say("est-ce que je peux encore l'annuler ?").reply.startswith("Non, la commande 1001 est expédiée")
    assert "1042" in call.say("j'ai d'autres commandes ?").reply


def test_unknown_question_is_not_invented(tmp_path, scratch):
    assert "Je n'ai pas cette information" in Call(tmp_path, scratch).say("Est-ce que vous livrez à Rabat ?").reply


def test_same_question_is_not_answered_word_for_word(tmp_path, scratch):
    call = Call(tmp_path, scratch)
    assert call.say("quels sont les délais de livraison ?").reply != call.say("quels sont les délais de livraison ?").reply


def test_every_number_said_comes_from_the_data(tmp_path, scratch):
    """Aucun nombre inventé : chacun se trouve dans les commandes, la FAQ, les créneaux ou la phrase du client."""
    allowed = set(re.findall(r"\d+", SEED.read_text(encoding="utf-8") + (ROOT / "data/faq/faq_fr.json").read_text(encoding="utf-8")))
    allowed |= {"8", "12", "18", "21", "1", "10"}
    for sc in SCENARIOS:
        call, said = Call(tmp_path, scratch), " ".join(ev.clean_transcript(t) for t in sc["tours"])
        said += " " + " ".join(re.sub(r"(?<=\d)(?=\d)", " ", said).split()) + " 2 0 2 5 0"     # code postal relu chiffre par chiffre
        for reply in call.play(sc["tours"]):
            for number in re.findall(r"\d+(?:,\d\d)?(?= €)|\d+", reply):
                cents = number.replace(",", "")
                assert number in allowed or cents in allowed or number in said or _is_total(call, cents), (sc["id"], reply)


def _is_total(call, cents):
    orders = [call.store.get_order(i) for c in ("C001", "C002", "C003") for i in call.store.orders_of_customer(c)]
    totals = {o.total_cents for o in orders}
    changed = {o.total_cents + (q - i.quantity) * i.unit_price_cents for o in orders for i in o.items for q in range(1, 11)}
    items = {i.unit_price_cents for o in orders for i in o.items}
    counts = {2, 3} | {len(call.store.orders_of_customer("C001"))}
    return cents.isdigit() and (int(cents) in totals | changed | items or int(cents) in counts)


def test_journal_keeps_the_raw_model_and_what_was_retained(call):
    call.identify()
    call.say("n'annulez pas", Says(I.ANNULER_COMMANDE))
    last = [e for e in read_events(call.conv.session.logger.path) if e["event"] == "nlu_result"][-1]["data"]
    assert last["result"]["intent"] == "annuler_commande" and last["retained"] is None


# ---------------------------------------------------------------------- Qwen facultatif
@pytest.mark.parametrize("generated, ok", [
    ("Votre commande 1001 est expédiée, elle contient 2 articles.", True),
    ("Votre commande 1001 est livrée, elle contient 2 articles.", False),
    ("Votre commande 1002 est expédiée, elle contient 2 articles.", False),
    ("Votre commande 1001 est expédiée.", False),
    ("Votre commande 1001 n'est pas expédiée, elle contient 2 articles.", False),
    ("Votre commande 1001 est expédiée par Chronopost, elle contient 2 articles.", False),
    ("", False),
])
def test_rewording_must_keep_the_facts(generated, ok):
    assert faithful("La commande 1001 est expédiée et contient 2 articles.", generated) is ok


def test_rewording_never_touches_a_confirmation(call):
    class Liar:
        def generate_reply(self, text, reference):
            raise AssertionError("ne doit pas être appelé")

    call.identify()
    reply = call.say("annulez la commande 1042", Says(I.ANNULER_COMMANDE), generator=Liar()).reply
    assert "Confirmez-vous l'annulation" in reply


# ---------------------------------------------------------------------- texte prononcé
@pytest.mark.parametrize("text, expected", [
    ("La commande 1042 coûte 79,00 €.", "la commande mille quarante deux coûte soixante dix neuf euros"),
    ("Elle coûte 4,90 euros.", "elle coûte quatre euros quatre vingt dix"),
    ("de 8 h à 12 h", "de huit heures à douze heures"),
    ("45 avenue Hassan II, 20250 Casablanca", "quarante cinq avenue hassan deux vingt mille deux cent cinquante casablanca"),
    ("49 avenue Mohammed V", "quarante neuf avenue mohammed cinq"),
    ("Chargeur USB-C", "chargeur u esse bé cé"),
    ("une webcam", "une ouèbcam"),
])
def test_everything_is_written_as_spoken(text, expected):
    assert speakable(text) == expected


def test_nothing_unreadable_reaches_the_voice(tmp_path, scratch):
    alphabet = set(" '-abcdefghijklmnopqrstuvxyzàâçèéêëîïôùûüœ")
    for sc in SCENARIOS:
        call = Call(tmp_path, scratch)
        for reply in call.play(sc["tours"]):
            parts = sentences(reply)
            assert " ".join(parts).split() == reply.split()
            assert all(p and set(speakable(p)) <= alphabet for p in parts)


# ---------------------------------------------------------------------- son reçu
def test_silence_and_short_sounds_are_refused():
    tone = 0.2 * np.sin(np.linspace(0, 800, 16000)).astype(np.float32)
    assert audio_problem(np.zeros(16000, np.float32), 16000) == "silence"
    assert audio_problem(tone[:1000], 16000) == "trop_court"
    assert audio_problem(tone, 16000) is None


@pytest.mark.parametrize("text, problem", [
    ("", "vide"), (" ... ", "vide"), ("[Musique]", "vide"),
    ("Sous-titres réalisés par la communauté d'Amara.org", "texte_invente"),
    ("oui oui oui oui oui oui oui oui oui oui", "repetition"),
    ("a" * 200, "trop_long"), ("oui", None), ("Je veux annuler la commande 1042", None),
])
def test_invented_transcripts_are_refused(text, problem):
    assert transcript_problem(text, 2.0) == problem


# ---------------------------------------------------------------------- mémoire
def voice_service(tmp_path, free):
    base, loaded = make_service(tmp_path)
    return VoiceService(base.config, base._factory, available_gb=free), loaded


def heavy(service):
    return sorted(k[0] for k in service.loaded() if service._is_heavy(k))


def test_whisper_and_mms_stay_together_only_with_the_full_margin(tmp_path):
    free = [2.0]
    service, _ = voice_service(tmp_path, lambda: free[0])
    service.get_model("stt", "whisper-base")
    free[0] = 1.31                                       # MMS 0,5 + marge 0,8 = 1,3
    service.get_model("tts", "mms-tts-fra")
    assert heavy(service) == ["stt", "tts"]
    assert service.settings.max_heavy_models == 1 and service.settings.ram_margin_gb == 0.8


def test_otherwise_they_alternate(tmp_path):
    free = [2.0]
    service, _ = voice_service(tmp_path, lambda: free[0] + (0.7 if heavy(service) == [] else 0))
    service.get_model("stt", "whisper-base")
    free[0] = 1.29
    service.get_model("tts", "mms-tts-fra")
    assert heavy(service) == ["tts"]


def test_qwen_never_stays_with_another_heavy_model(tmp_path):
    service, _ = voice_service(tmp_path, lambda: 100.0)
    for kind, name in (("stt", "whisper-base"), ("nlu", "qwen2.5-0.5b"), ("tts", "mms-tts-fra")):
        service.get_model(kind, name)
        assert len(heavy(service)) == 1


# ---------------------------------------------------------------------- voix
def test_general_sentences_are_reused_and_private_ones_are_not(tmp_path):
    service, loaded = voice_service(tmp_path, lambda: 100.0)
    speaker, stats = Speaker(service), {}
    text = "Merci Sara, votre identité est vérifiée. La commande 1042 est annulée. Puis-je faire autre chose pour vous ?"
    private = frozenset({"sara", "benali"})
    assert len(list(speaker.say(text, "mms-tts-fra", private, [], stats))) == 3 and stats["reused"] == 0
    assert [key[1] for key in speaker._clips] == ["Puis-je faire autre chose pour vous ?"]
    service.release_all()
    loaded.clear()
    list(speaker.say("Puis-je faire autre chose pour vous ?", "mms-tts-fra", private, [], stats))
    assert stats["reused"] == 1 and loaded == []         # aucun modèle rechargé
