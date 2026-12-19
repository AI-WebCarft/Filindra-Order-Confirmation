"""Décodage amélioré du STT from scratch : guidé par la FORME de la réponse, jamais par la réponse attendue."""

import numpy as np
import pytest

from voice_secretary import registry
from voice_secretary.stt.scratch_decoder import V, Decoder, acoustic_score
from voice_secretary.stt.scratch_guided import CORPUS, add_margins, reduce_noise
from voice_secretary.stt.scratch_model import targets_to_text, text_to_targets

BLANK = 0

FIRST, LAST = ["Sara", "Omar", "Camille"], ["Benali", "Ziani", "Roux"]


@pytest.fixture(scope="module")
def decoder():
    d = Decoder(CORPUS)
    d.use_names(FIRST, LAST)
    return d


def heard(text: str, sure: float = .97, frames: int = 2) -> np.ndarray:
    """Sortie du réseau comme s'il avait entendu `text` : chaque caractère pendant 2 trames, puis un blanc."""
    ids = [i for c in text_to_targets(text) for i in [c] * frames + [BLANK]]
    p = np.full((len(ids), V), (1 - sure) / (V - 1))
    p[np.arange(len(ids)), ids] = sure
    return np.log(p).astype(np.float32)


@pytest.mark.parametrize("said, asked", [
    ("mille quarante deux", "numero_commande"), ("le numéro est trois mille deux cent dix huit", "numero_commande"),
    ("un zéro six sept", "numero_commande"),
    ("vingt mille deux cent cinquante", "code_postal"), ("deux zéro deux cinq zéro", "code_postal"),
    ("je m'appelle omar ziani", "nom"), ("sara benali", "nom")])
def test_expected_forms_are_read_exactly(decoder, said, asked):
    reading = decoder.read(heard(said), [asked])
    assert reading.text == said and reading.guided and not reading.rejected


def test_grammar_repairs_a_damaged_answer(decoder):
    """Le son de « quarante » est abîmé : seule une forme de numéro possible est proposée."""
    lp = heard("mille quarante deux")
    lp[24:27] = np.log(1 / lp.shape[1])
    assert decoder.read(lp, ["numero_commande"]).text == "mille quarante deux"


@pytest.mark.parametrize("said", ["passez moi quelqu'un", "attendez je cherche", "je ne connais pas le numéro"])
@pytest.mark.parametrize("asked", ["nom", "code_postal", "numero_commande"])
def test_an_answer_of_another_kind_is_never_turned_into_the_expected_one(decoder, said, asked):
    reading = decoder.read(heard(said), [asked])
    assert not reading.guided and reading.text == said


def test_an_unknown_name_is_never_replaced_by_the_nearest_customer(decoder):
    text = decoder.read(heard("thomas verdier"), ["nom"]).text
    assert not any(n.lower() in text for n in FIRST + LAST)


def test_a_wrong_but_valid_number_stays_wrong(decoder):
    """Le décodeur ne connaît aucune commande : il lit 1043 si le client dit 1043, même si ce n'est pas la sienne."""
    assert decoder.read(heard("mille quarante trois"), ["numero_commande"]).text == "mille quarante trois"


def test_noise_is_refused_instead_of_guessed(decoder):
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 1, (60, heard("a").shape[1]))
    lp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    for asked in ((), ("nom",), ("numero_commande",)):
        reading = decoder.read(lp, asked)
        assert reading.text == "" and reading.rejected


def test_silence_gives_an_empty_text(decoder):
    lp = np.full((50, heard("a").shape[1]), np.log(1e-4), np.float32)
    lp[:, BLANK] = 0
    assert decoder.read(lp, ("nom",)).text == ""


def test_exact_search_is_at_least_as_good_as_any_sentence_of_the_grammar(decoder):
    lp = heard("mille quarante deux", sure=.5)
    best = decoder.grammar(("numero_commande",)).best(lp)
    for other in ("mille quarante deux", "mille quarante", "deux mille deux", "mille cinquante deux"):
        assert acoustic_score(lp, best) >= acoustic_score(lp, text_to_targets(other)) - 1.5
    assert targets_to_text(best) == "mille quarante deux"


def test_sound_preparation_keeps_length_and_level():
    t = np.arange(16000) / 16000
    voice = np.where((t > .3) & (t < .7), np.sin(2 * np.pi * 220 * t), 0).astype(np.float32)
    noisy = voice + np.random.default_rng(0).normal(0, .05, t.size).astype(np.float32)
    clean = reduce_noise(noisy)
    assert clean.shape == noisy.shape and np.abs(clean[:3000]).mean() < np.abs(noisy[:3000]).mean() * .6
    assert np.abs(clean[6000:10000]).mean() > np.abs(noisy[6000:10000]).mean() * .8
    padded = add_margins(clean, 16000)
    assert padded.size == 16000 + 2 * 6400 and np.array_equal(padded[6400:-6400], clean)


def test_the_application_uses_it_and_the_original_is_kept():
    from voice_secretary.stt import scratch_guided, scratch_stt

    assert registry.get_spec("stt", "stt-scratch").target.endswith("scratch_guided:GuidedScratchSTT")
    assert issubclass(scratch_guided.GuidedScratchSTT, scratch_stt.ScratchSTT)
    assert "transcribe" in vars(scratch_stt.ScratchSTT)
