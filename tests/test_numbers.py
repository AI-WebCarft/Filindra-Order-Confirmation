import pytest

from voice_secretary.text.numbers import digits_to_words, int_to_words, words_to_digits, words_to_int


@pytest.mark.parametrize("n,words", [
    (0, "zéro"), (1, "un"), (16, "seize"), (17, "dix-sept"), (21, "vingt-et-un"), (22, "vingt-deux"),
    (70, "soixante-dix"), (71, "soixante-et-onze"), (77, "soixante-dix-sept"), (80, "quatre-vingts"),
    (81, "quatre-vingt-un"), (91, "quatre-vingt-onze"), (99, "quatre-vingt-dix-neuf"),
    (100, "cent"), (200, "deux-cents"), (250, "deux-cent-cinquante"), (1000, "mille"),
    (1042, "mille-quarante-deux"), (2000, "deux-mille"), (20250, "vingt-mille-deux-cent-cinquante"),
    (80000, "quatre-vingt-mille"), (200000, "deux-cent-mille"), (75011, "soixante-quinze-mille-onze"),
])
def test_int_to_words(n, words):
    assert int_to_words(n) == words


@pytest.mark.parametrize("n", list(range(0, 2000)) + [9999, 20250, 75011, 99999, 31000, 13001, 44000])
def test_round_trip(n):
    assert words_to_int(int_to_words(n)) == n


@pytest.mark.parametrize("text,n", [
    ("mille quarante deux", 1042), ("Mille Quarante-Deux", 1042), ("vingt mille deux cent cinquante", 20250),
    ("quatre vingt dix sept", 97), ("soixante et onze", 71), ("cent", 100), ("deux cents", 200),
    ("bonjour", None), ("", None), ("et", None),
])
def test_words_to_int_variants(text, n):
    assert words_to_int(text) == n


def test_text_conversions():
    assert digits_to_words("commande 1042 code 20250") == "commande mille-quarante-deux code vingt-mille-deux-cent-cinquante"
    assert words_to_digits("la commande mille quarante-deux s'il vous plaît") == "la commande 1042 s il vous plait"
