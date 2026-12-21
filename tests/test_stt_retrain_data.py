"""Réentraînement du STT scratch (21/12/2026) : variations d'enregistrement et données courtes, sans entraînement."""

import csv
from pathlib import Path

import numpy as np
import pytest

from voice_secretary.data_prep import stt_data as D
from voice_secretary.training.stt_augment import (
    WaveAugment, add_noise, augment_wave, change_speed, colored_noise, reverberate,
)

ROOT = Path(__file__).resolve().parents[1]


def voice(seconds=1.5, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(16000 * seconds)) / 16000
    env = 0.5 * (1 + np.sin(2 * np.pi * 3 * t))
    return (0.3 * env * np.sin(2 * np.pi * 180 * t) + 0.01 * rng.standard_normal(t.size)).astype(np.float32)


# ------------------------------------------------------------------ variations d'enregistrement
def test_same_generator_same_variant_and_input_untouched():
    x = voice()
    keep = x.copy()
    a = augment_wave(x, np.random.default_rng([42, 7, 0]))
    b = augment_wave(x, np.random.default_rng([42, 7, 0]))
    c = augment_wave(x, np.random.default_rng([42, 8, 0]))
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.array_equal(x, keep)


@pytest.mark.parametrize("seed", range(40))
def test_variant_is_finite_bounded_and_of_plausible_length(seed):
    x = voice()
    y = augment_wave(x, np.random.default_rng(seed))
    assert y.dtype == np.float32 and np.isfinite(y).all() and np.abs(y).max() <= 1.0
    cfg = WaveAugment()
    assert x.size / max(cfg.speeds) - 2 <= y.size <= x.size / min(cfg.speeds) + 2 * cfg.pad_s * 16000 + 2
    assert np.abs(y).max() > 1e-3                                    # la parole n'a pas disparu


def test_speed_changes_duration():
    x = voice(1.0)
    assert change_speed(x, 1.1).size == round(16000 / 1.1)
    assert change_speed(x, 0.9).size == round(16000 / 0.9)
    assert change_speed(x, 1.0) is x


def test_noise_respects_the_requested_snr():
    x = voice(2.0)
    for snr in (5.0, 20.0):
        y = add_noise(x, snr, np.random.default_rng(1))
        noise = y - x
        got = 10 * np.log10(np.mean(x ** 2) / np.mean(noise ** 2))
        assert abs(got - snr) < 0.5


@pytest.mark.parametrize("seed", range(8))
def test_colored_noises_are_finite(seed):
    n = colored_noise(16000, np.random.default_rng(seed))
    assert n.shape == (16000,) and np.isfinite(n).all() and n.std() > 0


def test_reverb_keeps_length_and_level():
    x = voice()
    y = reverberate(x, 0.4, np.random.default_rng(3))
    assert y.size == x.size
    assert np.sqrt(np.mean(y ** 2)) == pytest.approx(np.sqrt(np.mean(x ** 2)), rel=1e-3)


def test_padding_adds_quiet_margins():
    cfg = WaveAugment(speeds=(1.0,), p_noise=0.0, p_reverb=0.0, p_band=0.0, p_pad=1.0, p_clip=0.0)
    x = voice(1.0)
    y = augment_wave(x, np.random.default_rng(5), cfg)
    assert y.size > x.size
    head = np.flatnonzero(np.abs(y) > 0.01)[0]
    assert head > 0 and np.abs(y[:head]).max() < 0.01


# ------------------------------------------------------------------ phrases du banc : jamais apprises
def test_bench_exclusion_file_matches_the_bench():
    rows = list(csv.DictReader(open(ROOT / "evaluation" / "stt_synthetique" / "phrases.csv", encoding="utf-8")))
    assert D.bench_texts() == {D.normalized(r["texte"]) for r in rows}
    assert "oui je confirme" in D.bench_texts()


def test_trainable_refuses_what_the_alphabet_cannot_write():
    assert D.trainable("Oui, je confirme la commande 1042.")
    assert D.trainable("Señor García")                              # ñ → n à la normalisation
    assert not D.trainable("Pékin, 北京")                            # serait perdu en silence
    assert not D.trainable("   ")


# ------------------------------------------------------------------ Common Voice : sélection
def cv_rows(speakers=6, clips=30):
    rows, durations = [], {}
    for s in range(speakers):
        for c in range(clips):
            path = f"common_voice_fr_{s:02d}{c:03d}.mp3"
            rows.append({"client_id": f"spk{s}", "path": path, "sentence": f"phrase numéro {c} du locuteur {s}"})
            durations[path] = 2.0 + (c % 9)                          # 2 à 10 s
    rows.append({"client_id": "spk0", "path": "long.mp3", "sentence": "trop long"})
    durations["long.mp3"] = 14.0
    rows.append({"client_id": "spk1", "path": "banc.mp3", "sentence": "Oui, je confirme."})
    durations["banc.mp3"] = 2.0
    rows.append({"client_id": "spk2", "path": "accent.mp3", "sentence": "北京"})
    durations["accent.mp3"] = 2.0
    return rows, durations


def test_common_voice_selection_caps_and_excludes():
    rows, durations = cv_rows()
    sel = D.select_common_voice(rows, durations, D.bench_texts(), minutes_per_speaker=1.0, max_hours=1.0)
    paths = {r["path"] for r in sel}
    assert not paths & {"long.mp3", "banc.mp3", "accent.mp3"}
    per = {}
    for r in sel:
        assert D.CV_MIN_S <= r["duree"] <= D.CV_MAX_S and D.trainable(r["texte"])
        per[r["locuteur"]] = per.get(r["locuteur"], 0) + r["duree"]
    assert len(per) == 6 and max(per.values()) <= 60.0


def test_common_voice_selection_respects_the_total_and_ignores_file_order():
    rows, durations = cv_rows()
    a = D.select_common_voice(rows, durations, set(), minutes_per_speaker=10, max_hours=100 / 3600)
    b = D.select_common_voice(list(reversed(rows)), durations, set(), minutes_per_speaker=10, max_hours=100 / 3600)
    assert a == b and sum(r["duree"] for r in a) <= 100
    assert len({r["locuteur"] for r in a}) >= 5                     # tour à tour : pas un seul locuteur


def test_cv_dev_spreads_over_speakers():
    rows, durations = cv_rows()
    dev = D.select_cv_dev(rows, durations, set(), n=12)
    assert len(dev) == 12 and {r["locuteur"] for r in dev} == {f"spk{s}" for s in range(6)}


# ------------------------------------------------------------------ parts vérifiées
def write_clips(tmp_path, n=5):
    import soundfile as sf

    clips = tmp_path / "clips"
    clips.mkdir()
    sel = []
    for k in range(n):
        name = f"c{k}.wav"
        sf.write(clips / name, voice(1.0, k), 16000)
        sel.append({"id": f"cv-c{k}", "path": name, "texte": f"phrase {k}", "duree": 1.0, "locuteur": f"s{k % 2}"})
    return clips, sel


def test_parts_round_trip_and_tampering_is_refused(tmp_path):
    pytest.importorskip("pyarrow")
    clips, sel = write_clips(tmp_path)
    man = D.write_parts(sel, clips, tmp_path / "parts", rows_per_part=2)
    assert [m["lignes"] for m in man] == [2, 2, 1]
    got = D.load_parts(tmp_path / "parts", man)
    assert [g["id"] for g in got] == [s["id"] for s in sel]
    assert got[0]["audio"] == (clips / "c0.wav").read_bytes() and got[0]["locuteur"] == "s0"
    (tmp_path / "parts" / "part-01.parquet").write_bytes(b"abime")
    with pytest.raises(ValueError, match="part-01"):
        D.load_parts(tmp_path / "parts", man)


# ------------------------------------------------------------------ corpus du domaine
def domain(tmp_path, rows):
    import soundfile as sf

    folder = tmp_path / "domaine"
    folder.mkdir()
    with open(folder / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["fichier", "texte", "locuteur", "jeu"])
        for k, (texte, loc, jeu) in enumerate(rows):
            sf.write(folder / f"d{k}.wav", voice(1.2, k), 16000)
            w.writerow([f"d{k}.wav", texte, loc, jeu])
    return folder


def test_domain_corpus_loads_and_skips_bench_sentences(tmp_path):
    folder = domain(tmp_path, [("mon code postal est trente mille", "A", "train"),
                               ("Oui, je confirme.", "A", "train"),
                               ("le numéro est mille quarante deux", "B", "validation")])
    got = D.load_domain(folder, {"L01"}, D.bench_texts())
    assert [r["texte"] for r in got["train"]] == ["mon code postal est trente mille"]
    assert len(got["validation"]) == 1 and got["train"][0]["duree"] == pytest.approx(1.2)


@pytest.mark.parametrize("rows, message", [
    ([("bonjour", "L01", "train")], "banc"),
    ([("bonjour", "A", "train"), ("merci", "A", "validation")], "à la fois"),
    ([("bonjour", "A", "test")], "jeu inconnu"),
    ([("北京", "A", "train")], "non représentable"),
])
def test_domain_corpus_refusals(tmp_path, rows, message):
    with pytest.raises(ValueError, match=message):
        D.load_domain(domain(tmp_path, rows), {"L01"}, D.bench_texts())



# ------------------------------------------------------------------ audit du 21/12 : recoupements entre sources (R2, R3)
def row(i, texte):
    return {"id": f"r{i}", "texte": texte, "audio": bytes([i])}


def test_drop_overlap_removes_exact_and_shared_8_word_sequences():
    long_val = "le colis est parti ce matin de notre entrepot de lyon pour vous"
    train = [row(0, "Oui je confirme"),                                       # identique à une validation courte
             row(1, "hier " + " ".join(long_val.split()[:9]) + " et demain"),  # partage 8 mots consécutifs
             row(2, "le colis est arrivé"),                                    # moins de 8 mots en commun : gardé
             row(3, "une phrase sans aucun rapport")]
    kept, n = D.drop_overlap(train, {"cv_dev": [row(9, "oui, je confirme.")], "fleurs": [row(8, long_val)]})
    assert [r["id"] for r in kept] == ["r2", "r3"] and n == 2
    D.check_no_leak(kept, {"cv_dev": [row(9, "oui, je confirme.")], "fleurs": [row(8, long_val)]})


def test_drop_overlap_lets_check_no_leak_pass_where_it_used_to_stop():
    val = {"cv_dev": [row(9, "il faisait beau sur la colline quand les enfants sont rentrés de l'école")]}
    train = [row(0, "ce jour là il faisait beau sur la colline quand les enfants sont rentrés tard"), row(1, "bonjour")]
    with pytest.raises(ValueError, match="recoupant"):
        D.check_no_leak(train, val)
    kept, n = D.drop_overlap(train, val)
    assert n == 1
    D.check_no_leak(kept, val)


def test_domain_validation_sentence_read_by_another_voice_is_not_learned(tmp_path):
    folder = domain(tmp_path, [("je voudrais suivre ma commande", "A", "train"),
                               ("mon code postal est trente mille", "A", "train"),
                               ("Je voudrais suivre ma commande.", "B", "validation")])
    got = D.load_domain(folder, {"L01"}, D.bench_texts())
    assert [r["texte"] for r in got["train"]] == ["mon code postal est trente mille"]
    D.check_no_leak(got["train"], {"domaine": got["validation"]})
