"""Données du STT scratch : vérification contre les manifests, exclusions de fuite, validation figée.

Aucune fonction ne modifie les données : elles lisent, vérifient et filtrent en mémoire.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

from voice_secretary.data_prep.mls_extract import sha256
from voice_secretary.evaluation.stt_metrics import normalize_for_wer

MAX_TRAIN_S, SEED, N_MLS_VAL, GRAM = 20.0, 42, 300, 8
VALIDATION_FILE = Path(__file__).with_name("stt_validation.json")
COUNTS = {"train": 3193, "validation": 289, "test": 676}


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# ------------------------------------------------------------------ fuites et liste de validation
def grams(text: str, n: int = GRAM) -> set[str]:
    w = normalize_for_wer(text).split()
    return {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}


def leaked_ids(train_texts: list[str], rows: list[dict], share: float = 0.5) -> list[str]:
    """Segments identiques à un texte de train, ou dont ≥ `share` des suites de 8 mots y figurent."""
    seen, exact = set(), set()
    for t in train_texts:
        exact.add(normalize_for_wer(t))
        seen |= grams(t)
    out = []
    for r in rows:
        g = grams(r["transcript"])
        if normalize_for_wer(r["transcript"]) in exact or (g and len(g & seen) / len(g) >= share):
            out.append(r["id"])
    return sorted(out)


def select_validation(dev: list[dict], excluded: list[str], n: int = N_MLS_VAL, seed: int = SEED) -> list[str]:
    """`n` segments répartis également entre locuteurs (tour à tour), indépendamment de l'ordre du fichier."""
    by: dict[str, list[str]] = {}
    for r in dev:
        if r["id"] not in excluded:
            by.setdefault(r["speaker_id"], []).append(r["id"])
    for spk, ids in by.items():
        random.Random(f"{seed}-{spk}").shuffle(ids := sorted(ids))
        by[spk] = ids
    out: list[str] = []
    while len(out) < n and any(by.values()):
        for spk in sorted(by):
            if by[spk] and len(out) < n:
                out.append(by[spk].pop())
    return sorted(out)


def load_validation(path: Path = VALIDATION_FILE) -> dict:
    v = json.loads(path.read_text(encoding="utf-8"))
    if set(v["mls_dev"]) & set(v["mls_dev_exclus"]) or len(set(v["mls_dev"])) != N_MLS_VAL:
        raise ValueError("stt_validation.json incohérent")
    return v


# ------------------------------------------------------------------ chargement vérifié
def check_parts(folder: Path, shards: list[dict], expected: int = 34) -> list[Path]:
    """Chaque part présente, au bon nom, à la bonne taille et au bon SHA-256 ; aucune part en trop."""
    if len(shards) != expected:
        raise ValueError(f"shards.csv : {len(shards)} lignes au lieu de {expected}")
    paths = [folder / f"part-{i:02d}.parquet" for i in range(expected)]
    extra = sorted(p.name for p in folder.glob("part-*.parquet") if p not in paths)
    if extra:
        raise ValueError(f"Parts inattendues : {extra}")
    for i, (p, s) in enumerate(zip(paths, shards, strict=True)):
        if f"train-{i:05d}-of-" not in s["fichier"]:
            raise ValueError(f"shards.csv : ordre inattendu ({s['fichier']})")
        if not p.exists() or p.stat().st_size != int(s["octets_part"]) or sha256(p) != s["sha256_part"]:
            raise ValueError(f"{p.name} absente ou différente de la version vérifiée")
    return paths


def _rows(paths: list[Path], cols: list[str]) -> list[dict]:
    import pyarrow.parquet as pq

    return [r for p in paths for r in pq.read_table(p, columns=cols).to_pylist()]


def _same(got: list[dict], manifest: list[dict], what: str) -> None:
    a = {r["id"]: (r["transcript"], round(float(r["audio_duration"]), 3)) for r in got}
    b = {r["id"]: (r["transcript"], round(float(r["audio_duration"]), 3)) for r in manifest}
    if len(got) != len(a) or len(manifest) != len(b) or a != b:
        raise ValueError(f"{what} : contenu différent du manifest vérifié")


def example(i: str, audio: bytes, text: str, dur: float, **k) -> dict:
    return {"id": i, "audio": audio, "texte": text, "duree": float(dur), **k}


def load_mls_train(folder: Path, man: Path, expected: int = 34) -> list[dict]:
    rows = _rows(check_parts(folder, read_csv(man / "shards.csv"), expected),
                 ["id", "audio", "audio_duration", "transcript"])
    _same(rows, read_csv(man / "segments_selectionnes.csv"), "MLS train")
    return [example(r["id"], r["audio"]["bytes"], r["transcript"], r["audio_duration"]) for r in rows
            if r["audio_duration"] <= MAX_TRAIN_S]


def load_mls_split(folder: Path, man: Path, split: str) -> list[dict]:
    rows = _rows([folder / f"{split}.parquet"], ["id", "audio", "audio_duration", "transcript"])
    _same(rows, read_csv(man / f"{split}_manifest.csv"), f"MLS {split}")
    return [example(r["id"], r["audio"]["bytes"], r["transcript"], r["audio_duration"]) for r in rows]


def load_fleurs(rows, manifest: list[dict], split: str) -> list[dict]:
    """`rows` : exemples FLEURS (audio non décodé), comparés ligne à ligne au manifest vérifié."""
    man = [m for m in manifest if m["split"] == split]
    out = []
    for k, (r, m) in enumerate(zip(rows, man, strict=True)):
        if (str(r["id"]), int(r["num_samples"]), r["transcription"]) != (m["id"], int(m["num_samples"]),
                                                                          m["transcription"]):
            raise ValueError(f"FLEURS {split}, ligne {k} : différente du manifest vérifié")
        out.append(example(f"fleurs-{split}-{k:04d}", r["audio"]["bytes"], r["transcription"],
                           int(r["num_samples"]) / 16000, genre={"0": "H", "1": "F"}.get(m["genre"], "?")))
    return out


def clean_train(rows: list[dict]) -> list[dict]:
    """Segments ≤ 20 s, audio non vide, sans doublon exact (mêmes octets)."""
    seen, out = set(), []
    for r in rows:
        if not r["audio"]:
            raise ValueError(f"{r['id']} : audio vide")
        h = hashlib.sha256(r["audio"]).digest()
        if r["duree"] <= MAX_TRAIN_S and h not in seen:
            seen.add(h)
            out.append(r)
    return out


def validation_sets(mls_dev: list[dict], fleurs_val: list[dict], v: dict) -> dict[str, list[dict]]:
    wanted = set(v["mls_dev"])
    mls = [r for r in mls_dev if r["id"] in wanted]
    if len(mls) != len(wanted) or len(fleurs_val) != v["fleurs_validation"]:
        raise ValueError("Validation incomplète")
    return {"mls_dev": mls, "fleurs_validation": fleurs_val}


def check_no_leak(train: list[dict], val: dict[str, list[dict]]) -> None:
    audio = {hashlib.sha256(r["audio"]).digest() for r in train}
    texts = [r["texte"] for r in train]
    for name, rows in val.items():
        if any(hashlib.sha256(r["audio"]).digest() in audio for r in rows):
            raise ValueError(f"{name} : un audio figure aussi dans train")
        bad = leaked_ids(texts, [{"id": r["id"], "transcript": r["texte"]} for r in rows])
        if bad:
            raise ValueError(f"{name} : textes recoupant train : {bad[:5]}")


def drop_overlap(train: list[dict], val: dict[str, list[dict]]) -> tuple[list[dict], int]:
    """Retire de train toute ligne dont le texte égale un texte de validation ou en partage une suite de 8 mots.

    Ajout de l'audit du 21/12/2026 : avec plusieurs sources (MLS, FLEURS, Common Voice, domaine), une phrase de
    validation peut figurer dans l'entraînement d'une autre source, et `check_no_leak` arrêterait le notebook. On
    écarte ces phrases de l'entraînement (jamais de la validation) ; `check_no_leak` reste le contrôle final.
    """
    exact, seen = set(), set()
    for rows in val.values():
        for r in rows:
            exact.add(normalize_for_wer(r["texte"]))
            seen |= grams(r["texte"])
    kept = [r for r in train if normalize_for_wer(r["texte"]) not in exact and not grams(r["texte"]) & seen]
    return kept, len(train) - len(kept)


# ------------------------------------------------------------------ données courtes (ajout du 21/12/2026)
# Diagnostic : MLS et FLEURS n'ont aucun segment de moins de 3 s, alors que les réponses au téléphone durent 1 à 3 s.
# On ajoute des phrases courtes lues par beaucoup de voix et de micros (Common Voice FR, CC0) et, si l'équipe en
# enregistre avec consentement, des phrases du domaine. Les phrases du banc de 36 (evaluation/stt_synthetique) ne sont
# JAMAIS apprises : elles servent à mesurer le modèle sur une voix réelle.
CV_MIN_S, CV_MAX_S = 1.0, 10.0
BANC_FILE = Path(__file__).with_name("stt_banc_exclus.json")


def normalized(text: str) -> str:
    return normalize_for_wer(text).replace("' ", "'").strip()


def trainable(text: str) -> bool:
    """Texte non vide dont chaque caractère normalisé appartient à l'alphabet du modèle (rien n'est perdu)."""
    from voice_secretary.stt.scratch_model import ALPHABET

    t = normalized(text)
    return bool(t) and set(t) <= set(ALPHABET)


def bench_texts(path: Path = BANC_FILE) -> set[str]:
    return set(json.loads(path.read_text(encoding="utf-8"))["textes_normalises"])


def read_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def cv_durations(path: Path) -> dict[str, float]:
    """clip_durations.tsv de Common Voice : nom du clip → durée en secondes."""
    return {r["clip"]: int(r["duration[ms]"]) / 1000 for r in read_tsv(path)}


def _cv_candidates(rows: list[dict], durations: dict[str, float], excluded: set[str],
                   min_s: float, max_s: float) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = {}
    for r in sorted(rows, key=lambda r: r["path"]):
        d = durations.get(r["path"])
        if d is None or not min_s <= d <= max_s or not trainable(r["sentence"]):
            continue
        if normalized(r["sentence"]) in excluded:
            continue
        by.setdefault(r["client_id"], []).append({"id": "cv-" + Path(r["path"]).stem, "path": r["path"],
                                                  "texte": r["sentence"], "duree": d, "locuteur": r["client_id"]})
    return by


def _round_robin(by: dict[str, list[dict]], seed: int, take) -> list[dict]:
    """Tour à tour entre locuteurs (ordre tiré au sort), clips mélangés : indépendant de l'ordre du fichier."""
    for spk in by:
        random.Random(f"{seed}-{spk}").shuffle(by[spk])
    speakers = sorted(by)
    random.Random(seed).shuffle(speakers)
    out: list[dict] = []
    while any(by[s] for s in speakers):
        progressed = False
        for s in speakers:
            if by[s] and take(out, by[s][-1]):
                out.append(by[s].pop())
                progressed = True
            elif by[s]:
                by[s].clear()                               # locuteur plein (ou total atteint) : on passe
        if not progressed:
            break
    return sorted(out, key=lambda r: r["id"])


def select_common_voice(rows: list[dict], durations: dict[str, float], excluded: set[str],
                        minutes_per_speaker: float = 20.0, max_hours: float = 60.0, min_s: float = CV_MIN_S,
                        max_s: float = CV_MAX_S, seed: int = SEED) -> list[dict]:
    """Clips de train.tsv : 1 à 10 s, texte entièrement représentable, ni banc ni validation, plafond par locuteur.

    Common Voice est dominé par quelques voix : le plafond par locuteur et le tour à tour gardent la variété.
    """
    by = _cv_candidates(rows, durations, excluded, min_s, max_s)
    per: dict[str, float] = {}
    total = [0.0]

    def take(out, r):
        if total[0] + r["duree"] > max_hours * 3600 or per.get(r["locuteur"], 0.0) + r["duree"] > minutes_per_speaker * 60:
            return False
        per[r["locuteur"]] = per.get(r["locuteur"], 0.0) + r["duree"]
        total[0] += r["duree"]
        return True

    return _round_robin(by, seed, take)


def select_cv_dev(rows: list[dict], durations: dict[str, float], excluded: set[str], n: int = 400,
                  seed: int = SEED) -> list[dict]:
    """`n` clips de dev.tsv répartis entre locuteurs : validation courte, voix et micros variés."""
    by = _cv_candidates(rows, durations, excluded, CV_MIN_S, CV_MAX_S)
    return _round_robin(by, seed, lambda out, r: len(out) < n)


def write_parts(selected: list[dict], clips: Path, out_dir: Path, rows_per_part: int = 4000) -> list[dict]:
    """Parquet (id, audio, duree, texte, locuteur) + une ligne de manifest par part (taille, SHA-256)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for k in range(0, len(selected), rows_per_part):
        chunk = selected[k:k + rows_per_part]
        table = pa.table({"id": [r["id"] for r in chunk],
                          "audio": [(clips / r["path"]).read_bytes() for r in chunk],
                          "duree": [float(r["duree"]) for r in chunk], "texte": [r["texte"] for r in chunk],
                          "locuteur": [r["locuteur"] for r in chunk]})
        path = out_dir / f"part-{k // rows_per_part:02d}.parquet"
        tmp = path.with_name(path.name + ".tmp")
        pq.write_table(table, tmp)
        tmp.replace(path)
        manifest.append({"fichier": path.name, "lignes": len(chunk), "octets": path.stat().st_size,
                         "sha256": sha256(path)})
    return manifest


def load_parts(folder: Path, manifest: list[dict], prefix: str = "") -> list[dict]:
    """Relit des parts écrites par `write_parts`, chacune vérifiée (taille, SHA-256, nombre de lignes)."""
    out = []
    for m in manifest:
        p = folder / m["fichier"]
        if not p.exists() or p.stat().st_size != int(m["octets"]) or sha256(p) != m["sha256"]:
            raise ValueError(f"{p.name} absente ou différente de la version vérifiée")
        rows = _rows([p], ["id", "audio", "duree", "texte", "locuteur"])
        if len(rows) != int(m["lignes"]):
            raise ValueError(f"{p.name} : {len(rows)} lignes au lieu de {m['lignes']}")
        out += [example(prefix + r["id"], r["audio"], r["texte"], r["duree"], locuteur=r["locuteur"]) for r in rows]
    return out


def load_domain(folder: Path, bench_speakers: set[str], excluded: set[str]) -> dict[str, list[dict]]:
    """Phrases du domaine enregistrées avec consentement : manifest.csv (fichier, texte, locuteur, jeu).

    Refusé : un locuteur du banc d'évaluation (la mesure doit rester faite sur une voix inconnue), un même locuteur
    dans train et validation, un jeu inconnu, un texte non représentable. Une phrase du banc n'est jamais apprise, ni
    une phrase de la validation du domaine (même lue par une autre voix).
    """
    import soundfile as sf

    out: dict[str, list[dict]] = {"train": [], "validation": []}
    for r in read_csv(folder / "manifest.csv"):
        if r["jeu"] not in out:
            raise ValueError(f"{r['fichier']} : jeu inconnu « {r['jeu']} » (train ou validation)")
        if r["locuteur"] in bench_speakers:
            raise ValueError(f"{r['fichier']} : le locuteur {r['locuteur']} sert au banc d'évaluation")
        if not trainable(r["texte"]):
            raise ValueError(f"{r['fichier']} : texte non représentable par le modèle")
        if r["jeu"] == "train" and normalized(r["texte"]) in excluded:
            continue
        path = folder / r["fichier"]
        out[r["jeu"]].append(example("dom-" + Path(r["fichier"]).stem, path.read_bytes(), r["texte"],
                                     sf.info(str(path)).duration, locuteur=r["locuteur"]))
    both = {r["locuteur"] for r in out["train"]} & {r["locuteur"] for r in out["validation"]}
    if both:
        raise ValueError(f"Locuteurs à la fois en train et en validation : {sorted(both)}")
    out["train"], _ = drop_overlap(out["train"], {"validation": out["validation"]})
    return out


# ------------------------------------------------------------------ archive Common Voice (lecture en flux)
def _tar_members(archive: Path):
    import tarfile

    with tarfile.open(archive, "r|*") as tar:                       # flux : l'archive n'est jamais décompressée en entier
        for m in tar:
            if m.isfile():
                yield m, tar


def extract_tsvs(archive: Path, dest: Path, lang: str = "fr") -> Path:
    """Extrait seulement les .tsv de la langue (première passe) ; rend le dossier qui les contient."""
    dest.mkdir(parents=True, exist_ok=True)
    for m, tar in _tar_members(archive):
        parts = Path(m.name).parts
        if len(parts) >= 2 and parts[-2] == lang and m.name.endswith(".tsv"):
            (dest / parts[-1]).write_bytes(tar.extractfile(m).read())
    for need in ("train.tsv", "dev.tsv", "clip_durations.tsv"):
        if not (dest / need).exists():
            raise ValueError(f"{need} absent de l'archive : est-ce bien une version Common Voice « {lang} » ?")
    return dest


def extract_clips(archive: Path, names: set[str], dest: Path, lang: str = "fr") -> int:
    """Extrait seulement les clips retenus (seconde passe) ; vérifie qu'aucun ne manque."""
    dest.mkdir(parents=True, exist_ok=True)
    found = set()
    for m, tar in _tar_members(archive):
        parts = Path(m.name).parts
        if len(parts) >= 3 and parts[-3] == lang and parts[-2] == "clips" and parts[-1] in names:
            (dest / parts[-1]).write_bytes(tar.extractfile(m).read())
            found.add(parts[-1])
    missing = names - found
    if missing:
        raise ValueError(f"{len(missing)} clips retenus absents de l'archive, par exemple {sorted(missing)[:3]}")
    return len(found)


def known_eval_texts(manifests: Path) -> set[str]:
    """Textes normalisés de toutes les validations et de tous les tests (MLS, FLEURS) et du banc : jamais appris."""
    texts = set(bench_texts())
    texts |= {normalized(r["transcription"]) for r in read_csv(manifests / "fleurs" / "fleurs_fr_fr.csv")
              if r["split"] in ("validation", "test")}
    for split in ("dev", "test"):
        texts |= {normalized(r["transcript"]) for r in read_csv(manifests / "mls_plan_b" / f"{split}_manifest.csv")}
    return texts
