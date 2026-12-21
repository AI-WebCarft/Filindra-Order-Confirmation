"""Génère les notebooks Colab de l'étape 5 à partir de listes de cellules (contenu versionné et relisible).

Usage : .venv\\Scripts\\python.exe tools\\make_notebooks.py
⚠️ Les notebooks téléchargent des datasets : ils ne doivent être exécutés qu'après accord (seuil d'approbation).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def notebook(cells: list[dict]) -> dict:
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                                        "name": "python3"},
                                         "language_info": {"name": "python"}, "accelerator": "None"},
            "nbformat": 4, "nbformat_minor": 5}


COMMON_SETUP = r'''
# --- Configuration commune ------------------------------------------------------------
# Dossier du projet sur Google Drive (compte DÉDIÉ au projet, 15 Go libres – §4.5).
# Y déposer au préalable le dossier `data/manifests/` du dépôt (fichiers texte, quelques Ko).
from google.colab import drive
drive.mount("/content/drive")

import os, shutil, json, hashlib, time
from pathlib import Path
DRIVE = Path("/content/drive/MyDrive/VoiceSecretary")
MANIFESTS = DRIVE / "manifests"
LOCAL = Path("/content/work")            # disque temporaire de la session Colab
LOCAL.mkdir(parents=True, exist_ok=True)
assert MANIFESTS.exists(), f"Copiez data/manifests/ du dépôt dans {MANIFESTS}"

def drive_usage_gb(path=DRIVE):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9

def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while (b := f.read(chunk)):
            h.update(b)
    return h.hexdigest()

print(f"Occupation du dossier projet sur Drive : {drive_usage_gb():.2f} Go (alerte à 10,4 Go – §4.5)")
!df -h /content | tail -1
'''

# ======================================================================================
def embed_modules(rel_paths: list[str]) -> dict:
    """Cellule qui recrée les modules testés du dépôt dans /content/vs (code identique à celui des tests)."""
    files = {p: (ROOT / "src" / p).read_text(encoding="utf-8") for p in rel_paths}
    return code(
        "# Modules du dépôt, recopiés à l'identique par tools/make_notebooks.py (ne pas modifier ici)\n"
        "import json, sys\nfrom pathlib import Path\n"
        f"FILES = json.loads({json.dumps(json.dumps(files, ensure_ascii=False))})\n"
        "for rel, src in FILES.items():\n"
        "    p = Path('/content/vs') / rel\n"
        "    p.parent.mkdir(parents=True, exist_ok=True)\n"
        "    p.write_text(src, encoding='utf-8')\n"
        "sys.path.insert(0, '/content/vs')\n"
        "print(len(FILES), 'modules écrits')\n"
    )


MLS_MODULES = [
    "voice_secretary/__init__.py",
    "voice_secretary/data_prep/__init__.py",
    "voice_secretary/data_prep/mls_selection.py",
    "voice_secretary/data_prep/mls_extract.py",
]

SIWIS_MODULES = [
    "voice_secretary/__init__.py",
    "voice_secretary/data_prep/__init__.py",
    "voice_secretary/data_prep/mls_extract.py",
    "voice_secretary/data_prep/siwis.py",
]

NB03 = [
    md(r'''
# 03 – Préparation des données STT (FLEURS + MLS French, plan B)

**⚠️ Seuil d'approbation** : ce notebook télécharge ≈ 20 Go (MLS train 16,9 Go + FLEURS 2,9 Go), un fichier MLS à la fois. Si la lecture distante des colonnes est impossible, les fichiers MLS sont téléchargés deux fois (≈ 34 Go transférés), toujours un à la fois. Ne l'exécuter qu'après accord de l'équipe.

Références : architecture v5, §4.1, §4.2 a-c, §4.5, §5.1.
- **FLEURS `fr_fr`** : on enregistre le manifest, puis le cache local est supprimé.
- **MLS French** : les lignes ne sont **ni triées ni groupées par locuteur**. Passe 1 : index des 34 fichiers (métadonnées) et sélection exacte. Passe 2 : extraction de l'audio retenu, en **Opus d'origine**.
- **Reprise** : après une coupure, « Tout exécuter » saute les index et les fichiers déjà terminés **et vérifiés**. Seul le fichier en cours est retéléchargé.
- Code : modules du dépôt recopiés à l'identique, testés par `tests/test_mls_selection.py` et `tests/test_notebook03_execution.py`.
'''),
    code(COMMON_SETUP),
    code(r'''
!pip -q install "datasets>=3" huggingface_hub pyarrow soundfile
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"     # téléchargement HTTP simple : aucun cache annexe ne s'accumule
import io, pandas as pd, pyarrow.parquet as pq, soundfile as sf
from huggingface_hub import HfFileSystem, hf_hub_download, list_repo_files

GB = 1e9
def free_gb(path):
    return shutil.disk_usage(path).free / GB
print(f"Libre : disque Colab {free_gb(LOCAL):.1f} Go, Drive {free_gb(DRIVE):.1f} Go")
assert free_gb(LOCAL) >= 10, "Moins de 10 Go libres sur le disque Colab"
assert free_gb(DRIVE) >= 3, "Moins de 3 Go libres sur Drive"
'''),
    embed_modules(MLS_MODULES),
    md("## 1. FLEURS `fr_fr` (benchmark commun – test figé)"),
    code(r'''
FLEURS_REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"   # révision figée (§4.2 a)
FLEURS_CSV = MANIFESTS / "fleurs" / "fleurs_fr_fr.csv"
if not FLEURS_CSV.exists():
    from datasets import load_dataset
    fleurs = load_dataset("google/fleurs", "fr_fr", revision=FLEURS_REV, cache_dir=str(LOCAL / "fleurs"))
    rows = []
    for split in ("train", "validation", "test"):
        # métadonnées seulement : la colonne audio est retirée pour ne pas décoder les 4 158 fichiers
        for ex in fleurs[split].remove_columns(["audio"]):
            rows.append({"split": split, "id": ex["id"], "num_samples": ex["num_samples"],
                         "duree_s": ex["num_samples"] / 16000, "genre": ex["gender"],
                         "transcription": ex["transcription"], "raw_transcription": ex["raw_transcription"]})
    counts = pd.Series([r["split"] for r in rows]).value_counts().to_dict()
    assert counts == {"train": 3193, "validation": 289, "test": 676}, counts
    FLEURS_CSV.parent.mkdir(exist_ok=True)
    tmp = FLEURS_CSV.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, FLEURS_CSV)
    del fleurs
    shutil.rmtree(LOCAL / "fleurs", ignore_errors=True)
man = pd.read_csv(FLEURS_CSV)
print(man.groupby("split")["duree_s"].agg(["count", "sum"]).assign(heures=lambda d: d["sum"] / 3600))
print(f"Libre sur Colab : {free_gb(LOCAL):.1f} Go")
'''),
    md("## 2. MLS – plan de sélection et accès"),
    code(r'''
from voice_secretary.data_prep.mls_extract import extract_shard, index_shard, load_index, publish, with_download
from voice_secretary.data_prep.mls_selection import missing_units, select_segments

REPO, REV = "facebook/multilingual_librispeech", "2e83e61823b4c47dcbcb1980bb88601274127609"
EXPECTED_ROWS = 258213                         # train, vérifié sur l'API (§4.2 c)
MIN_HOURS, MAX_HOURS = 30, 50                  # objectif du plan B
PLAN_DIR = MANIFESTS / "mls_plan_b"
OUT = DRIVE / "data" / "mls_plan_b"
WORK = LOCAL / "mls"

cfg = json.loads((PLAN_DIR / "selection_config.json").read_text(encoding="utf-8"))
assert cfg["revision"] == REV and cfg["depot"] == REPO
CAP_S = cfg["plafond_minutes_par_locuteur"] * 60
plan = pd.read_csv(PLAN_DIR / "chapitres_retenus.csv", dtype={"speaker_id": str, "chapter_id": str})
rank = {(r.speaker_id, r.chapter_id): r.ordre_tirage for r in plan.itertuples()}
assert len(rank) == len(plan) == cfg["unites_retenues"]
train_files = sorted(f for f in list_repo_files(REPO, repo_type="dataset", revision=REV)
                     if f.startswith("french/train-"))
assert len(train_files) == 34, len(train_files)

fs = HfFileSystem()
def open_remote(name):                         # lecture de colonnes par plages, sans l'audio
    return fs.open(f"datasets/{REPO}@{REV}/{name}", "rb", block_size=1 << 20)

def download(name, dest):                      # vrai fichier dans `dest` (pas un lien vers un cache)
    return hf_hub_download(REPO, name, repo_type="dataset", revision=REV, local_dir=str(dest))

print(len(plan), "unités candidates,", plan.speaker_id.nunique(), "locuteurs ; plafond", CAP_S / 60, "min")
'''),
    md("## 3. Passe 1 – index des 34 fichiers (sans audio) et sélection exacte"),
    code(r'''
index_paths = [OUT / "index" / f"{Path(f).stem}.parquet" for f in train_files]
for name, path in zip(train_files, index_paths):
    t0 = time.time()
    index_shard(name, path, WORK, open_remote, download)
    print(f"{name} : index prêt, {time.time() - t0:.0f} s, libre sur Colab {free_gb(LOCAL):.1f} Go")
index = load_index(train_files, index_paths)
assert len(index) == EXPECTED_ROWS, f"{len(index)} lignes au lieu de {EXPECTED_ROWS}"

kept = select_segments(index, rank, CAP_S)
hours = sum(r["audio_duration"] for r in kept) / 3600
absent = missing_units(index, rank)
lost = sorted(set(plan.speaker_id) - {r["speaker_id"] for r in kept})
print(f"{len(kept)} segments, {hours:.2f} h, {len({r['speaker_id'] for r in kept})} locuteurs")
print(len(absent), "unité(s) du plan absente(s) des données :", absent)
assert not lost, f"Locuteurs sans aucun segment : {lost}"
assert MIN_HOURS <= hours <= MAX_HOURS, f"{hours:.2f} h : hors de l'objectif {MIN_HOURS}-{MAX_HOURS} h"
'''),
    md("## 4. Passe 2 – extraction de l'audio retenu (reprise automatique)"),
    code(r'''
by_shard = {f: [r for r in kept if r["shard"] == f] for f in train_files}
parts = [OUT / f"part-{i:02d}.parquet" for i in range(len(train_files))]
unexpected = sorted(p.name for p in OUT.glob("part-*.parquet") if p not in parts)
assert not unexpected, f"Fichiers inattendus dans {OUT} : {unexpected}"
receipts = []
for name, part in zip(train_files, parts):
    t0 = time.time()
    receipts.append(extract_shard(name, by_shard[name], part, OUT / "recus" / f"{part.stem}.json", WORK, download))
    print(f"{name} : {receipts[-1]['lignes_retenues']} segments, {time.time() - t0:.0f} s, "
          f"libre Colab {free_gb(LOCAL):.1f} Go / Drive {free_gb(DRIVE):.1f} Go")
'''),
    md("## 5. Contrôle final et manifests de reproductibilité (§4.2 b)"),
    code(r'''
meta = pd.concat([pq.read_table(p, columns=["id", "speaker_id", "chapter_id", "audio_duration", "transcript",
                                            "shard", "ligne"]).to_pandas() for p in parts], ignore_index=True)
assert meta.id.is_unique and set(meta.id) == {r["id"] for r in kept}, "parts différentes de la sélection"
meta["speaker_id"] = meta.speaker_id.astype(str)
per = meta.groupby("speaker_id")["audio_duration"].sum().div(60).rename("minutes").reset_index()
assert per.minutes.max() <= CAP_S / 60 + 1e-6, "plafond dépassé"
per = per.merge(plan.drop_duplicates("speaker_id")[["speaker_id", "gender"]], on="speaker_id", validate="1:1")
meta.to_csv(PLAN_DIR / "segments_selectionnes.csv", index=False)
per.to_csv(PLAN_DIR / "totaux_par_locuteur.csv", index=False)
pd.DataFrame(receipts).to_csv(PLAN_DIR / "shards.csv", index=False)
size_gb = sum(p.stat().st_size for p in parts) / GB
(PLAN_DIR / "RESUME.md").write_text(
    f"# MLS French – plan B\n\n- Heures retenues : {meta.audio_duration.sum() / 3600:.2f} h\n- Segments : {len(meta)}\n"
    f"- Locuteurs : {len(per)} ({per.groupby('gender').size().to_dict()})\n"
    f"- Plafond : {CAP_S / 60} min/locuteur, graine {cfg['seed']}, révision {REV}\n"
    f"- Unités du plan absentes des données : {absent}\n- Taille sur Drive : {size_gb:.2f} Go\n"
    f"- Date : {time.strftime('%Y-%m-%d')}\n- Attribution : MLS (Pratap et al., 2020), CC BY 4.0\n", encoding="utf-8")
print((PLAN_DIR / "RESUME.md").read_text(encoding="utf-8"))
'''),
    md("## 6. MLS dev / test (tests complémentaires, 2 × 157 Mo)"),
    code(r'''
def save_split(local, split):
    table = pq.read_table(local, columns=["id", "speaker_id", "audio_duration", "transcript"])
    assert table.num_rows == {"dev": 2416, "test": 2426}[split], table.num_rows
    publish(local, OUT / f"{split}.parquet")
    table.to_pandas().to_csv(PLAN_DIR / f"{split}_manifest.csv", index=False)   # écrit en dernier

for split in ("dev", "test"):
    if not (PLAN_DIR / f"{split}_manifest.csv").exists():
        with_download(f"french/{split}-00000-of-00001.parquet", download, WORK, lambda p, s=split: save_split(p, s))
print(f"Libre sur Drive : {free_gb(DRIVE):.1f} Go")
'''),
    md("## 7. Décodage Opus et fréquence d'échantillonnage (à vérifier AVANT tout entraînement – §4.2 c)"),
    code(r'''
sample = pd.concat([pd.read_parquet(p, columns=["id", "audio", "audio_duration"]).head(1) for p in parts]).head(10)
for r in sample.itertuples():
    data, sr = sf.read(io.BytesIO(r.audio["bytes"]))
    print(r.id, "sr =", sr, "canaux =", 1 if data.ndim == 1 else data.shape[1],
          f"durée décodée {len(data) / sr:.2f} s vs audio_duration {r.audio_duration:.2f} s")
    assert abs(len(data) / sr - r.audio_duration) < 0.2, f"durée décodée incohérente pour {r.id}"
# Si cette cellule échoue, ne pas contourner : envoyer le message (solution de repli au §4.2 c).
'''),
]

# ======================================================================================
NB05 = [
    md(r'''
# 05 – Préparation des données TTS (SIWIS, sous-ensemble neutre)

**⚠️ Seuil d'approbation** : téléchargement du ZIP officiel (**2 868 830 753 octets**, soit 2,67 Gio) depuis Edinburgh DataShare sur le disque de Colab. Aucun GPU.
Références : §2.8, §4.2 d, §4.5. Licence CC BY 4.0 (attribution §4.6).

1. Téléchargement repris en cas de coupure réseau ; **taille et MD5 officiels** vérifiés.
2. Inventaire strict : parties 1 et 2, style neutre, 8 175 enregistrements. Format 44,1 kHz mono 16 bits imposé.
3. Segments ≤ 10 s, découpage train/dev/test propre au projet (graine 42 ; SIWIS n'en fournit pas).
4. FLAC 22,05 kHz mono 16 bits, groupé par 500 dans des fichiers Parquet sur Drive.
5. Relecture complète depuis Drive. Le ZIP temporaire n'est supprimé qu'après.

**Session coupée ?** Refaire « Tout exécuter » : les parts terminées sont vérifiées puis sautées (le ZIP est retéléchargé s'il en manque).
**Erreur affichée (dont 403) ?** Ne pas relancer ni contourner : copier le message.
'''),
    code(COMMON_SETUP),
    code("!pip -q install soundfile librosa soxr pyarrow"),
    embed_modules(SIWIS_MODULES),
    code(r'''
from voice_secretary.data_prep import siwis
assert drive_usage_gb() + 1.0 <= 10.4, "Budget Drive (§4.5) dépassé : s'arrêter et le signaler"
OUT, SIWIS_MAN = DRIVE / "data" / "siwis_neut_22k", MANIFESTS / "siwis"
# Facultatif : ZIP officiel déposé à la main (docs/GUIDE_COLAB.md, « Accès refusé »). Absent → téléchargement DataShare.
DEPOT = DRIVE / "depot" / "SiwisFrenchSpeechSynthesisDatabase.zip"
summary = siwis.prepare(OUT, SIWIS_MAN, LOCAL / "siwis", deposit=DEPOT)
print(json.dumps(summary, ensure_ascii=False, indent=1))
print(f"Drive : {drive_usage_gb():.2f} Go")
'''),
    md("## Écoute de contrôle (à noter dans le compte rendu : texte et audio correspondent-ils ?)"),
    code(r'''
import pyarrow.parquet as pq
from IPython.display import Audio, display
for part in sorted(OUT.glob("*.parquet"))[::6]:
    row = pq.read_table(part).slice(0, 1).to_pylist()[0]
    print(row["id"], "|", row["split"], "|", row["texte"])
    display(Audio(data=row["audio"]))
'''),
]


STT_MODULES = [
    "voice_secretary/__init__.py", "voice_secretary/audio.py", "voice_secretary/config.py",
    "voice_secretary/text/__init__.py", "voice_secretary/text/normalize.py", "voice_secretary/text/numbers.py",
    "voice_secretary/text/spoken.py",
    "voice_secretary/evaluation/__init__.py", "voice_secretary/evaluation/stt_metrics.py",
    "voice_secretary/evaluation/stt_final.py",
    "voice_secretary/data_prep/__init__.py", "voice_secretary/data_prep/mls_extract.py",
    "voice_secretary/data_prep/stt_data.py", "voice_secretary/data_prep/stt_validation.json",
    "voice_secretary/stt/__init__.py", "voice_secretary/stt/base.py", "voice_secretary/stt/scratch_model.py",
    "voice_secretary/stt/scratch_stt.py", "voice_secretary/stt/whisper_stt.py",
    "voice_secretary/training/__init__.py", "voice_secretary/training/stt_train.py",
    "voice_secretary/training/stt_augment.py", "voice_secretary/data_prep/stt_banc_exclus.json",
]

NB04 = [
    md(r'''
# 04 – Entraînement du STT « from scratch » (CNN + BiLSTM + CTC)

**⚠️ Seuil d'approbation** : entraînement GPU sur Colab. Par défaut, « Tout exécuter » **s'arrête à la première cellule de configuration**.

- **Deux étapes** : `ETAPE = "essai"` (par défaut) vérifie M0, la vitesse et la reprise sur le vrai GPU, en **1 h au plus**, puis s'arrête (`EssaiTermine`, ce n'est pas une erreur). `ETAPE = "entrainement"` demande un second accord. Le temps de l'essai compte dans le budget total.
- **Budget GPU** : compteur sur Drive (`gpu_stt.json`), M0, mesure de vitesse, validations et test final compris. Le téléchargement de FLEURS et l'inactivité entre cellules ne sont pas comptés.
- **Données** : parts MLS vérifiées par SHA-256, FLEURS comparé au manifest, 8 segments dev recoupant train exclus, validation figée.
- **M0** : sur-apprentissage de 20 phrases réelles (WER < 0,3), sinon arrêt.
- **Planning** : vitesse mesurée, puis nombre de pas fixé une fois pour toutes, pour que le taux d'apprentissage descende jusqu'au bout.
- **Reprise exacte** après coupure : refaire « Tout exécuter » avec les mêmes réglages.
- **Test final** : seulement si `EVALUER_TEST = True`, une seule fois. Il interdit ensuite tout entraînement.
- **Erreur affichée ?** Ne pas contourner ni supprimer de fichier : copier le message.
- Les anciens checkpoints supprimés vont dans la **corbeille Drive** et comptent dans le quota : la vider en fin de session.
'''),
    code(COMMON_SETUP),
    code(r'''
ETAPE = "essai"              # "essai" : M0 + vitesse + reprise, puis ARRÊT ; "entrainement" : seulement après accord
GPU_APPROUVE = False         # passer à True après accord explicite
HOURS_BUDGET = None          # heures GPU approuvées, par exemple 10.0
EVALUER_TEST = False         # True uniquement à la fin, quand plus rien ne doit changer
assert GPU_APPROUVE and HOURS_BUDGET, "Entraînement GPU non approuvé : ne pas continuer"
assert ETAPE in ("essai", "entrainement"), ETAPE
assert ETAPE == "entrainement" or (HOURS_BUDGET <= 1.0 and not EVALUER_TEST), "Essai : 1 h de GPU au plus, sans test"

class EssaiTermine(Exception):
    """Arrêt volontaire : ce n'est pas une erreur."""

assert drive_usage_gb() + 0.6 <= 10.4, "Budget Drive (§4.5) dépassé : s'arrêter et le signaler"
!pip -q install soundfile librosa "datasets>=3" pyarrow pyyaml
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
assert DEVICE == "cuda", "Activer un GPU : Exécution > Modifier le type d'exécution"
!nvidia-smi --query-gpu=name,memory.total --format=csv
'''),
    embed_modules(STT_MODULES),
    md("## 1. Données vérifiées (gardées compressées en mémoire, décodées lot par lot)"),
    code(r'''
from dataclasses import replace
import random
from voice_secretary.data_prep import stt_data as D
from voice_secretary.training.stt_train import (GPUClock, LazyAudioDataset, Trainer, TrainConfig, data_fingerprint,
                                                check_resume, epoch_batches, export_best, measure_speed, plan_steps, write_json)
from voice_secretary.stt.scratch_model import STTConfig
from datasets import Audio, load_dataset

MLS, MLS_MAN = DRIVE / "data" / "mls_plan_b", MANIFESTS / "mls_plan_b"
FLEURS_MAN = D.read_csv(MANIFESTS / "fleurs" / "fleurs_fr_fr.csv")
FLEURS_REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"

def fleurs(split):
    rows = load_dataset("google/fleurs", "fr_fr", split=split, revision=FLEURS_REV, cache_dir=str(LOCAL / "hf"))
    out = D.load_fleurs(rows.cast_column("audio", Audio(decode=False)), FLEURS_MAN, split)
    assert len(out) == D.COUNTS[split], (split, len(out))
    return out

def dataset(rows):
    return LazyAudioDataset([(r["audio"], r["texte"]) for r in rows], [r["duree"] for r in rows])

v = D.load_validation()
train_rows = D.clean_train(D.load_mls_train(MLS, MLS_MAN) + fleurs("train"))
val_rows = D.validation_sets(D.load_mls_split(MLS, MLS_MAN, "dev"), fleurs("validation"), v)
D.check_no_leak(train_rows, val_rows)
train = dataset(train_rows)
val = {k: (lambda ds: [ds[i] for i in range(len(ds))])(dataset(rows)) for k, rows in val_rows.items()}
DATA_ID = data_fingerprint([[r["id"], r["texte"], r["duree"]] for r in train_rows],
                           {k: [[r["id"], r["texte"]] for r in rows] for k, rows in val_rows.items()})
print(f"train : {len(train)} exemples, {sum(train.durations) / 3600:.2f} h")
print("validation :", {k: len(x) for k, x in val.items()}, "| empreinte", DATA_ID[:16])
'''),
    md("## 2. Jalon M0 : sur-apprentissage de 20 phrases réelles"),
    code(r'''
M0_MAX_WER = 0.3
CKPT = DRIVE / "checkpoints" / "stt_scratch"
clock = GPUClock(DRIVE / "checkpoints" / "gpu_stt.json", HOURS_BUDGET)
print(f"GPU : {clock.hours:.2f} h consommées sur {HOURS_BUDGET} h")
m0_file = CKPT / "m0.json"
if not (m0_file.exists() and json.loads(m0_file.read_text())["data_id"] == DATA_ID):
    m0 = [train[i] for i in random.Random(42).sample(range(len(train)), 20)]
    m0_cfg = TrainConfig(lr=1e-3, batch_seconds=200, max_epochs=300, eval_every_steps=100, save_every_steps=10**9,
                         save_every_minutes=10**6, augment=False, schedule="constant")
    shutil.rmtree(LOCAL / "m0", ignore_errors=True)
    with clock:
        m0_trainer = Trainer(LOCAL / "m0", STTConfig(), m0_cfg, device=DEVICE)
        r = m0_trainer.fit(m0, m0, clock=clock)
        diag = m0_trainer.diagnose(m0)
    print("M0 :", r)
    print(f"Diagnostic (poids finaux) : WER {diag['wer']:.3f}, CER {diag['cer']:.3f}, blancs {diag['blancs']:.2f}, "
          f"sorties vides {diag['sorties_vides']}/20")
    for k, p in enumerate(diag["phrases"]):
        print(f"[{k:2d}] CER {p['cer']:.2f} blancs {p['blancs']:.2f} trames/car. {p['trames_par_caractere']:.2f}\n"
              f"     réf. : {p['reference'][:110]}\n     préd.: {p['prediction'][:110]}")
    write_json(CKPT / "m0_diagnostic.json", {"data_id": DATA_ID, "resultat": r, **diag})     # avant l'assertion
    assert r["best_wer"] < M0_MAX_WER, "M0 NON ATTEINT : s'arrêter et envoyer l'affichage"
    write_json(m0_file, {"data_id": DATA_ID, "wer": r["best_wer"]})
print("M0 atteint :", json.loads(m0_file.read_text()))
'''),
    md("## 3. Vitesse et reprise réelles → nombre de pas (fixé une seule fois, à l'étape entraînement)"),
    code(r'''
BASE = TrainConfig(lr=1e-3, batch_seconds=160, max_epochs=40)
GPU = torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu"
plan_file, speed_file = CKPT / "plan.json", CKPT / "vitesse.json"

def measured():
    """Mesure déjà faite, sur les mêmes données et le même GPU."""
    d = json.loads(speed_file.read_text()) if speed_file.exists() else {}
    return d if (d.get("data_id"), d.get("gpu")) == (DATA_ID, GPU) else None

if not plan_file.exists() and not measured():
    for name in ("vitesse", "reprise"):
        shutil.rmtree(LOCAL / name, ignore_errors=True)
    with clock:
        step_s, eval_s = measure_speed(train, train.durations, val, STTConfig(), BASE, DEVICE, LOCAL / "vitesse", clock)
        pairs = check_resume(train, train.durations, STTConfig(), BASE, DEVICE, LOCAL / "reprise", clock)
    write_json(speed_file, {"data_id": DATA_ID, "gpu": GPU, "s_par_pas": step_s, "s_par_validation": eval_s,
                            "pas_par_epoque": len(epoch_batches(train.durations, BASE, 0)), "pertes_reprise": pairs,
                            "memoire_gpu_go": torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else 0})

if ETAPE == "essai":
    m = measured()
    print(json.dumps(m, ensure_ascii=False, indent=1))
    print(f"GPU consommé jusqu'ici : {clock.hours:.2f} h (compté dans tout budget ci-dessous)")
    for h in (4, 6, 8, 10, 12):
        try:
            k = plan_steps(h - clock.hours, m["s_par_pas"], m["s_par_validation"], m["pas_par_epoque"], BASE,
                           reserve_h=0.8)
            print(f"plafond {h} h → {k} pas, {k / m['pas_par_epoque']:.1f} époques")
        except RuntimeError as e:
            print(f"plafond {h} h → {e}")
    raise EssaiTermine("ESSAI TERMINÉ (arrêt volontaire). Envoyer l'affichage ci-dessus ; ne rien lancer d'autre.")

if not plan_file.exists():
    m = measured()
    write_json(plan_file, {**m, "max_steps": plan_steps(clock.remaining, m["s_par_pas"], m["s_par_validation"],
                                                        m["pas_par_epoque"], BASE, reserve_h=0.8)})
plan = json.loads(plan_file.read_text())
assert plan["data_id"] == DATA_ID, "Les données ont changé depuis le calcul du planning : s'arrêter et le signaler"
print(plan, f"→ {plan['max_steps'] / plan['pas_par_epoque']:.1f} époques")
'''),
    md("## 4. Entraînement complet (reprenable, budget plafonné)"),
    code(r'''
trainer = Trainer(CKPT, STTConfig(), replace(BASE, max_steps=plan["max_steps"]), device=DEVICE, data_id=DATA_ID)
trainer.resume()
with clock:
    result = trainer.fit(train, val, durations=train.durations, clock=clock, reserve_h=0.6)
print(result, f"\nGPU : {clock.hours:.2f} h | Drive : {drive_usage_gb():.2f} Go")
'''),
    md("## 5. Export du meilleur modèle (validation seulement, aucun test)"),
    code(r'''
MODEL = DRIVE / "models" / "stt_scratch"
print("Meilleur modèle :", export_best(CKPT, MODEL))
print("À copier dans le dépôt local : models/stt_scratch/ (model.pt + config.json)")
'''),
    md("## 6. Test final – une seule fois (`EVALUER_TEST`)\n\n"
       "FLEURS test (commun) puis MLS test (complémentaire). Scratch et whisper-base dans les mêmes conditions."),
    code(r'''
if not EVALUER_TEST:
    print("Test final NON exécuté (EVALUER_TEST = False).")
else:
    import transformers
    from voice_secretary.evaluation.stt_final import open_final_test, run_final
    from voice_secretary.stt.scratch_stt import ScratchSTT
    from voice_secretary.stt.whisper_stt import WhisperSTT
    RESULT = MANIFESTS / "stt_test_final.json"
    assert clock.remaining >= 0.5, "Budget GPU insuffisant pour le test final (0,5 h réservée) : accord nécessaire"

    def tick():
        clock.tick()
        assert clock.remaining > 0, "Budget GPU épuisé pendant le test : s'arrêter et le signaler (reprise possible)"

    sha = open_final_test(CKPT, MODEL, RESULT)                       # verrou écrit AVANT de lire le test
    sets = {"fleurs_test": fleurs("test"), "mls_test": D.load_mls_split(MLS, MLS_MAN, "test")}
    WHISPER_REV = "e37978b90ca9030d5170a5c07aadb050351a65bb"
    models = {"stt-scratch": lambda: ScratchSTT(checkpoint=MODEL, device=DEVICE),
              "whisper-base": lambda: WhisperSTT("whisper-base", device=DEVICE, revision=WHISPER_REV)}
    info = {"machine": torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu", "torch": torch.__version__,
            "transformers": transformers.__version__, "whisper_revision": WHISPER_REV, "fleurs_revision": FLEURS_REV}
    with clock:
        report = run_final(models, sets, sha, CKPT / "test_final", RESULT, info, tick)
    print(json.dumps(report, ensure_ascii=False, indent=1))
'''),
]


# ======================================================================================
# Réentraînement du 21/12/2026 (diagnostic : WER 0,62 dès la validation, aucune phrase courte, aucune variation
# d'enregistrement). Les notebooks 03 et 04 restent la trace exacte du premier entraînement.
NB03B = [
    md(r'''
# 03b – Phrases courtes pour le STT « from scratch » : Common Voice FR

**⚠️ Seuil d'approbation** : téléchargement de l'archive Common Voice FR (plusieurs dizaines de Go) sur le **disque de Colab**, jamais sur Drive. Seule une sélection d'environ 60 h (≈ 1,5 Go) est écrite sur Drive. Aucun GPU.

Pourquoi (diagnostic du 21/12/2026) : MLS et FLEURS n'ont **aucun segment de moins de 3 s**. Les réponses au téléphone durent 1 à 3 s, et le modèle n'a jamais entendu de micros variés.

- **Licence** : Common Voice est publié en **CC0**. Le téléchargement demande d'accepter les conditions de Mozilla sur la page du jeu de données (Mozilla Data Collective) : c'est à vous de le faire.
- **Téléchargement** : par l'API Mozilla Data Collective (section 0, clé API saisie de façon masquée), version 28.0, archive `common-voice-scripted-speech-28-0-french-dace965c.tar.gz` (28,59 Go). `CV_URL` reste possible à la place.
- **Sélection** (`stt_data.select_common_voice`) :
  - clips de 1 à 10 s de `train.tsv` ;
  - texte entièrement écrivable par le modèle ;
  - au plus 20 min par voix, en tour à tour entre les voix (Common Voice est dominé par quelques voix).
- **Exclusions** : aucune phrase du banc de 36, des validations ou des tests MLS et FLEURS. `test.tsv` n'est jamais lu.
- **Validation courte** : 400 clips de `dev.tsv`, répartis entre les voix (`cv_dev`).
- **Reprise** : si la sélection est déjà sur Drive, elle est relue et vérifiée (SHA-256), rien n'est retéléchargé.
- **Erreur affichée ?** Ne pas contourner : copier le message.
'''),
    code(COMMON_SETUP),
    code(r'''
CV_APPROUVE = False          # passer à True après accord : téléchargement de l'archive sur le disque Colab
CV_URL = None                # lien de l'archive Common Voice FR, copié après acceptation des conditions de Mozilla
HEURES_CV, MINUTES_PAR_LOCUTEUR, N_DEV = 60.0, 20.0, 400
assert CV_APPROUVE, "Téléchargement Common Voice non approuvé : ne pas continuer"
assert drive_usage_gb() + 1.8 <= 10.4, "Budget Drive (§4.5) dépassé : s'arrêter et le signaler"
!pip -q install pyarrow soundfile
'''),
    embed_modules(STT_MODULES),
    md(r'''
## 0. Archive Common Voice 28.0 FR par l'API Mozilla Data Collective (disque Colab uniquement)

Exécuter **A, B puis C, une par une**. Ces trois cellules ne font rien si la sélection est déjà sur Drive ou si l'archive est déjà dans `/content/work`.

- **A** demande la clé API par une saisie masquée (`getpass`) : elle n'est ni affichée, ni écrite dans le notebook, ni sur disque.
- **B** demande un lien temporaire à l'API, vérifie l'espace disque, télécharge l'archive dans `/content/work` (jamais sur Drive) avec reprise après coupure, puis contrôle la taille exacte et le checksum fourni par l'API. Le lien signé n'est jamais affiché.
- **C** lit l'archive en flux et vérifie qu'elle a la structure attendue par le chargeur (`fr/train.tsv`, `fr/dev.tsv`, `fr/clip_durations.tsv`, `fr/clips/*.mp3`), sans rien écrire.

Ne lancer « 1. Sélection vérifiée » qu'après validation des sorties de B et C.
'''),
    code(r'''
# Cellule A – Clé API Mozilla Data Collective : saisie masquée, jamais affichée ni écrite sur disque.
# Ne collez JAMAIS la clé dans le code d'une cellule.
from getpass import getpass

CV_DEJA_PREPARE = (DRIVE / "data" / "common_voice_fr" / "manifest_parts.json").exists()
CV_ARCHIVE_PRESENTE = (LOCAL / "common_voice_fr.tar.gz").exists()
MDC_API_KEY = None
if CV_DEJA_PREPARE or CV_ARCHIVE_PRESENTE:
    print("Sélection déjà sur Drive ou archive déjà présente : aucune clé nécessaire.")
elif CV_URL:
    print("CV_URL est renseigné : l'API n'est pas utilisée.")
else:
    MDC_API_KEY = getpass("Clé API Mozilla Data Collective (saisie masquée) : ").strip()
    assert MDC_API_KEY, "Clé vide : arrêt"
    print("Clé reçue. Elle reste en mémoire pour cette session uniquement.")
'''),
    code(r'''
# Cellule B – Archive Common Voice 28.0 FR → disque temporaire de Colab (/content/work), jamais Drive.
# Ni le lien signé ni la clé ne sont affichés ou écrits sur disque.
import errno, hashlib, shutil, time
from datetime import datetime, timedelta, timezone
from urllib.parse import urlsplit
import requests
import urllib3
from tqdm.auto import tqdm

DATASET_ID = "cmxnx2e4900g107o0qec27lcb"
NOM_ATTENDU = "common-voice-scripted-speech-28-0-french-dace965c.tar.gz"
TAILLE_DOC = 28_590_000_000                    # taille annoncée sur la page du jeu de données
API = f"https://mozilladatacollective.com/api/datasets/{DATASET_ID}/download"
ARCH = LOCAL / "common_voice_fr.tar.gz"        # nom attendu par la cellule « 1. Sélection vérifiée »
PART = ARCH.with_name(ARCH.name + ".part")
META = LOCAL / "cv_telechargement.json"       # nom, taille, checksum : jamais le lien ni la clé
MARGE = 8_000_000_000                          # .tsv extraits + clips retenus + marge
assert LOCAL in ARCH.parents and Path("/content/drive") not in ARCH.parents, ARCH

ERREURS = {401: "clé API absente ou invalide",
           403: "profil incomplet, conditions du jeu non acceptées ou accès non approuvé",
           404: "jeu de données introuvable", 410: "jeu de données retiré",
           429: "quota atteint (7 téléchargements par jour, remis à zéro à minuit UTC)"}


class Interruption(Exception):
    pass


def demander_lien():
    """POST à l'API → (lien, taille ou None, checksum, expiration, hôte). Erreurs sans clé ni lien."""
    try:
        r = requests.post(API, headers={"Authorization": f"Bearer {MDC_API_KEY}",
                                        "Content-Type": "application/json"}, timeout=60)
    except requests.RequestException as e:
        raise RuntimeError(f"API injoignable ({type(e).__name__})") from None
    if r.status_code != 200:
        raise RuntimeError(f"API : HTTP {r.status_code} – {ERREURS.get(r.status_code, 'réponse inattendue')}")
    try:
        p = r.json()
    except ValueError:
        raise RuntimeError("API : réponse non JSON") from None
    url = p.get("downloadUrl") if isinstance(p, dict) else None
    if not url:
        raise RuntimeError(f"Réponse API sans downloadUrl (champs reçus : {sorted(p) if isinstance(p, dict) else '?'})")
    if p.get("filename") and p["filename"] != NOM_ATTENDU:
        raise RuntimeError(f"Archive proposée « {p['filename']} » au lieu de « {NOM_ATTENDU} » : arrêt")
    if urlsplit(url).scheme != "https":
        raise RuntimeError("Lien de téléchargement non HTTPS : arrêt")
    try:
        expire = datetime.fromisoformat(str(p["expiresAt"]).replace("Z", "+00:00"))
        if expire.tzinfo is None:
            expire = expire.replace(tzinfo=timezone.utc)
    except (KeyError, ValueError):
        expire = datetime.now(timezone.utc) + timedelta(hours=11)
        print("⚠ Expiration du lien non fournie : supposée dans 11 h")
    taille = int(p["sizeBytes"]) if p.get("sizeBytes") else None
    return url, taille, str(p.get("checksum") or "").strip().lower(), expire, urlsplit(url).netloc


def total_annonce(r, deja):
    """Taille totale d'après la réponse du stockage (Content-Range ou Content-Length), sinon None."""
    plage = r.headers.get("Content-Range", "")
    if "/" in plage and plage.rsplit("/", 1)[1].isdigit():
        return int(plage.rsplit("/", 1)[1])
    longueur = r.headers.get("Content-Length", "")
    return int(longueur) + (deja if r.status_code == 206 else 0) if longueur.isdigit() else None


def verifier_checksum(chemin, checksum, taille):
    valeur = checksum.split(":")[-1]
    algo = {64: "sha256", 32: "md5"}.get(len(valeur))
    if not algo or any(c not in "0123456789abcdef" for c in valeur):
        print(f"⚠ Checksum dans un format non reconnu ({len(valeur)} caractères) : NON vérifié")
        return "non vérifié"
    h = hashlib.new(algo)
    with open(chemin, "rb") as f, tqdm(total=taille, unit="B", unit_scale=True, unit_divisor=1024,
                                       desc=algo.upper()) as barre:
        for bloc in iter(lambda: f.read(16 << 20), b""):
            h.update(bloc)
            barre.update(len(bloc))
    if h.hexdigest() != valeur:
        raise RuntimeError(f"{algo.upper()} différent de celui de l'API : archive corrompue. "
                           f"Rien n'est renommé ni supprimé ; me transmettre cette sortie.")
    print(f"✅ {algo.upper()} conforme à celui de l'API")
    return algo


def telecharger():
    url, taille, checksum, expire, hote = demander_lien()
    print(f"Archive : {NOM_ATTENDU} | {(taille or TAILLE_DOC) / 1e9:.2f} Go"
          f"{'' if taille else ' (taille de la page : non fournie par l’API)'} | hôte {hote} | "
          f"lien valable jusqu'au {expire:%d/%m %H:%M} UTC")
    print("Checksum fourni par l'API :", "oui" if checksum else "NON (intégrité vérifiée seulement à la lecture)")

    deja = PART.stat().st_size if PART.exists() else 0
    if taille and deja > taille:
        raise RuntimeError("Fichier partiel plus grand que l'archive : le supprimer à la main puis relancer")
    libre, besoin = shutil.disk_usage(LOCAL).free, (taille or TAILLE_DOC) - deja + MARGE
    print(f"Disque Colab : {libre / 1e9:.1f} Go libres, {besoin / 1e9:.1f} Go nécessaires")
    if libre < besoin:
        raise RuntimeError("Espace disque insuffisant sur Colab : arrêt avant tout téléchargement")

    barre = tqdm(total=taille or TAILLE_DOC, initial=deja, unit="B", unit_scale=True, unit_divisor=1024,
                 desc="Common Voice 28.0 FR")
    essais = renouvellements = 0
    try:
        while taille is None or deja < taille:
            avant = deja
            try:
                if datetime.now(timezone.utc) > expire - timedelta(minutes=10):
                    renouvellements += 1
                    if renouvellements > 3:
                        raise RuntimeError("Lien renouvelé 3 fois sans succès : arrêt pour préserver le quota")
                    url, _, _, expire, _ = demander_lien()
                    print("Lien renouvelé (expiré ou proche de l'expiration).")
                with requests.get(url, headers={"Range": f"bytes={deja}-"}, stream=True, timeout=(30, 120)) as r:
                    if r.status_code in (401, 403):            # lien expiré ou refusé : en redemander un
                        expire = datetime.now(timezone.utc)
                        raise Interruption(f"HTTP {r.status_code} sur le stockage")
                    if r.status_code == 200 and deja:          # reprise ignorée par le serveur : repartir de zéro
                        print("Le serveur ignore la reprise : redémarrage depuis 0")
                        deja = avant = 0
                        barre.reset(total=taille or TAILLE_DOC)
                    elif r.status_code == 206:
                        if not r.headers.get("Content-Range", "").startswith(f"bytes {deja}-"):
                            raise Interruption("Content-Range inattendu")
                    elif r.status_code != 200:
                        raise Interruption(f"HTTP {r.status_code} sur le stockage")
                    total = total_annonce(r, deja)
                    if taille is None and total:
                        taille = total
                        barre.reset(total=taille)
                        barre.update(deja)
                    elif total and total != taille:
                        raise RuntimeError(f"Le stockage annonce {total} octets, l'API {taille} : arrêt")
                    with open(PART, "ab" if deja else "wb") as f:
                        for bloc in r.raw.stream(8 << 20, decode_content=False):
                            f.write(bloc)
                            deja += len(bloc)
                            barre.update(len(bloc))
                if taille is None:
                    raise RuntimeError("Taille de l'archive inconnue (ni API ni stockage) : arrêt")
                if deja == avant:
                    raise Interruption("connexion fermée sans données")
                essais = 0
            except (requests.RequestException, urllib3.exceptions.HTTPError, OSError, Interruption) as e:
                if isinstance(e, OSError) and e.errno == errno.ENOSPC:
                    raise RuntimeError("Disque Colab plein pendant le téléchargement : arrêt") from None
                essais += 1
                detail = str(e) if isinstance(e, Interruption) else type(e).__name__   # jamais l'URL
                if essais > 20:
                    raise RuntimeError(f"Échec après 20 reprises ({detail}). Relancer la cellule : "
                                       f"le téléchargement reprendra à {deja / 1e9:.2f} Go.") from None
                attente = min(300, 15 * essais)
                print(f"Interruption ({detail}) – reprise dans {attente} s, {deja / 1e9:.2f} Go déjà reçus")
                time.sleep(attente)
                deja = PART.stat().st_size if PART.exists() else 0
                barre.reset(total=taille or TAILLE_DOC)
                barre.update(deja)
    finally:
        barre.close()
        url = None

    recu = PART.stat().st_size
    if recu != taille:
        raise RuntimeError(f"Taille reçue {recu} ≠ taille annoncée {taille} : rien n'est renommé")
    print(f"✅ Taille exacte : {recu} octets")
    verifie = verifier_checksum(PART, checksum, taille) if checksum else "non fourni"
    META.write_text(json.dumps({"filename": NOM_ATTENDU, "sizeBytes": taille, "checksum": checksum,
                                "checksum_verifie": verifie}), encoding="utf-8")
    PART.rename(ARCH)
    print(f"Archive prête : {ARCH} ({ARCH.stat().st_size / 1e9:.2f} Go). Son contenu n'est pas encore lu.")


try:
    if CV_DEJA_PREPARE:
        print("Sélection déjà sur Drive : aucun téléchargement.")
    elif ARCH.exists():
        print(f"Archive déjà présente ({ARCH.stat().st_size / 1e9:.2f} Go) : pas de nouveau téléchargement.")
    elif CV_URL:
        print("CV_URL renseigné : la cellule « 1. Sélection vérifiée » téléchargera l'archive.")
    else:
        telecharger()
finally:
    MDC_API_KEY = None                         # la clé n'est plus nécessaire
!df -h /content | tail -1
'''),
    code(r'''
# Cellule C – Structure réelle de l'archive comparée à ce que lit le chargeur du 03b. Aucune écriture.
import io, tarfile
from pathlib import PurePosixPath
import soundfile as sf

if CV_DEJA_PREPARE:
    print("Sélection déjà sur Drive : contrôle de l'archive inutile.")
elif not ARCH.exists():
    print("Archive absente : contrôle impossible, « 1. Sélection vérifiée » la téléchargera depuis CV_URL.")
else:
    BESOINS = {"train.tsv", "dev.tsv", "clip_durations.tsv"}
    tailles, entetes, premiere, prefixes, mp3 = {}, {}, {}, set(), None
    t0, n = time.time(), 0
    with tarfile.open(ARCH, "r|gz") as tar:
        for m in tar:
            n += 1
            if n % 100_000 == 0:
                print(f"  … {n} entrées lues ({time.time() - t0:.0f} s)")
            if not m.isfile():
                continue
            parts = PurePosixPath(m.name).parts
            if len(parts) >= 2 and parts[-2] == "fr" and m.name.endswith(".tsv"):       # règle de D.extract_tsvs
                prefixes.add("/".join(parts[:-2]))
                lignes = tar.extractfile(m).read(1 << 16).decode("utf-8", "replace").splitlines() + ["", ""]
                tailles[parts[-1]] = m.size
                entetes[parts[-1]], premiere[parts[-1]] = lignes[0].split("\t"), lignes[1].split("\t")
            elif (mp3 is None and len(parts) >= 3 and parts[-3] == "fr" and parts[-2] == "clips"
                  and m.name.endswith(".mp3")):                                           # règle de D.extract_clips
                mp3 = (parts[-1], tar.extractfile(m).read())
            if BESOINS <= tailles.keys() and mp3:
                break
    print(f"Lecture arrêtée après {n} entrées ({time.time() - t0:.0f} s)")
    print("Dossier des .tsv :", sorted(prefixes))
    print(".tsv trouvés :", {k: f"{v / 1e6:.1f} Mo" for k, v in sorted(tailles.items())})
    manque = BESOINS - tailles.keys()
    assert not manque, f"Absents : {sorted(manque)} → NE PAS lancer la sélection, me transmettre cette sortie"
    for k in ("train.tsv", "dev.tsv"):
        print(f"Colonnes {k} :", entetes[k])
        assert {"client_id", "path", "sentence"} <= set(entetes[k]), f"{k} : colonnes attendues absentes"
    print("Colonnes clip_durations.tsv :", entetes["clip_durations.tsv"])
    assert entetes["clip_durations.tsv"][:2] == ["clip", "duration[ms]"], "clip_durations.tsv : format inattendu"
    chemin = dict(zip(entetes["train.tsv"], premiere["train.tsv"]))["path"]
    assert "/" not in chemin and chemin.endswith(".mp3"), f"path inattendu dans train.tsv : {chemin}"
    int(premiere["clip_durations.tsv"][1])
    assert mp3, "Aucun clip fr/clips/*.mp3 trouvé"
    audio, sr = sf.read(io.BytesIO(mp3[1]), dtype="float32")
    print(f"Clip décodé : {sr} Hz, {len(audio) / sr:.2f} s, {'stéréo' if audio.ndim == 2 else 'mono'}")
    if not any("cv-corpus-28.0-2026-12-04" in p for p in prefixes):
        print("⚠ Dossier différent de cv-corpus-28.0-2026-12-04 : me le signaler (n'empêche pas la lecture)")
    print("✅ Structure compatible avec le chargeur du 03b. Attendre la validation avant « 1. Sélection vérifiée ».")
'''),
    md("## 1. Sélection vérifiée, écrite sur Drive"),
    code(r'''
import subprocess
from voice_secretary.data_prep import stt_data as D

OUT = DRIVE / "data" / "common_voice_fr"
DONE = OUT / "manifest_parts.json"
if DONE.exists():
    m = json.loads(DONE.read_text(encoding="utf-8"))
    for split in ("train", "dev"):
        D.load_parts(OUT / split, m[split])                     # relecture complète : chaque part vérifiée
    print("Déjà préparé et vérifié.")
else:
    ARCH = LOCAL / "common_voice_fr.tar.gz"
    if not ARCH.exists():
        assert CV_URL, "Renseigner CV_URL (lien de l'archive Common Voice FR)"
        part = ARCH.with_name(ARCH.name + ".part")
        subprocess.run(["wget", "-q", "-c", "-O", str(part), CV_URL], check=True)
        part.rename(ARCH)
    print(f"Archive : {ARCH.stat().st_size / 1e9:.2f} Go")
    tsv = D.extract_tsvs(ARCH, LOCAL / "cv_tsv")
    durations = D.cv_durations(tsv / "clip_durations.tsv")
    excluded = D.known_eval_texts(MANIFESTS)
    dev = D.select_cv_dev(D.read_tsv(tsv / "dev.tsv"), durations, excluded, n=N_DEV)
    excluded |= {D.normalized(r["texte"]) for r in dev}
    train = D.select_common_voice(D.read_tsv(tsv / "train.tsv"), durations, excluded,
                                  minutes_per_speaker=MINUTES_PAR_LOCUTEUR, max_hours=HEURES_CV)
    train, n_overlap = D.drop_overlap(train, {"cv_dev": dev})         # aucune suite de 8 mots partagée avec cv_dev
    print(f"Écartés de train (recoupent cv_dev) : {n_overlap}")
    assert not {r["locuteur"] for r in train} & {r["locuteur"] for r in dev}, "Une voix à la fois en train et en dev"
    clips = LOCAL / "cv_clips"
    D.extract_clips(ARCH, {r["path"] for r in train + dev}, clips)
    m = {"source": ARCH.name, "archive_octets": ARCH.stat().st_size, "licence": "CC0 (Mozilla Common Voice)",
         "regle": {"duree_s": [D.CV_MIN_S, D.CV_MAX_S], "minutes_par_locuteur": MINUTES_PAR_LOCUTEUR,
                   "heures_max": HEURES_CV, "graine": D.SEED, "exclus": "banc, validations et tests MLS/FLEURS"},
         "train": D.write_parts(train, clips, OUT / "train"), "dev": D.write_parts(dev, clips, OUT / "dev"),
         "heures_train": round(sum(r["duree"] for r in train) / 3600, 2),
         "locuteurs_train": len({r["locuteur"] for r in train}), "clips_dev": len(dev),
         "locuteurs_dev": len({r["locuteur"] for r in dev})}
    telechargement = LOCAL / "cv_telechargement.json"                  # écrit par la cellule B (sans lien ni clé)
    m["archive"] = json.loads(telechargement.read_text(encoding="utf-8")) if telechargement.exists() else None
    m["dossier_corpus"] = sorted(prefixes) if "prefixes" in globals() else None     # relevé par la cellule C
    print("Traçabilité :", m["archive"], m["dossier_corpus"])
    for target in (DONE, MANIFESTS / "common_voice_fr" / "manifest_parts.json"):   # en dernier : atteste la fin
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(target)
print({k: m[k] for k in ("heures_train", "locuteurs_train", "clips_dev", "locuteurs_dev")})
print(f"Drive : {drive_usage_gb():.2f} Go")
'''),
    md("## Écoute de contrôle (texte et audio correspondent-ils ?)"),
    code(r'''
import pyarrow.parquet as pq
from IPython.display import Audio, display
for split in ("train", "dev"):
    row = pq.read_table(sorted((OUT / split).glob("*.parquet"))[0]).slice(0, 1).to_pylist()[0]
    print(split, "|", row["id"], "|", round(row["duree"], 2), "s |", row["texte"])
    display(Audio(data=row["audio"]))
'''),
]

NB04B = [
    md(r'''
# 04b – Réentraînement du STT « from scratch » à partir du modèle actuel

**⚠️ Seuil d'approbation** : entraînement GPU sur Colab, **budget distinct** du premier (`gpu_stt_v2.json`). Par défaut, « Tout exécuter » **s'arrête à la première cellule de configuration**.

Pourquoi (diagnostic du 21/12/2026) :
- WER de validation de 0,62 et 0,59 à 0,63 sur une vraie voix : le modèle est faible partout ;
- 58,5 h de livres lus, aucune phrase de moins de 3 s, aucune variation de micro ni de bruit.

Ce qui change par rapport au notebook 04 :
- **Départ depuis le modèle actuel** (`models/stt_scratch`, appris de zéro), vérifié par SHA-256. Aucun poids extérieur au projet.
- **Données** : MLS + FLEURS + **Common Voice FR** (notebook 03b), plus des **phrases du domaine** si l'équipe en a enregistré avec consentement (`data/domaine/manifest.csv`). Les phrases et les voix du banc de 36 ne sont **jamais** apprises.
- **Variations d'enregistrement** à chaque lot (`stt_augment`) : vitesse, gain, bruit, réverbération, bande passante, silences. Les lots suivants sont préparés dans `WORKERS` fils pendant que le GPU calcule ; la vitesse mesurée à l'essai inclut ce coût.
- **Choix du meilleur modèle** sur les validations les plus proches d'un appel (FLEURS, `cv_dev`, `domaine`). MLS dev reste mesuré.
- **Journal** : perte d'entraînement et WER sur 200 phrases d'entraînement à chaque validation, pour distinguer sous-apprentissage et sur-apprentissage.
- **Sorties séparées** : `checkpoints/stt_scratch_v2`, `models/stt_scratch_v2`. Le premier modèle et ses checkpoints ne sont jamais modifiés.

Comme le 04 : deux étapes (`essai` puis `entrainement`), M0, nombre de pas fixé une fois, reprise exacte, test final unique.
'''),
    code(COMMON_SETUP),
    code(r'''
ETAPE = "essai"              # "essai" : M0 + vitesse + reprise, puis ARRÊT ; "entrainement" : seulement après accord
GPU_APPROUVE = False         # passer à True après accord explicite
HOURS_BUDGET = None          # heures GPU approuvées pour CE réentraînement (compteur distinct du premier)
EVALUER_TEST = False         # True uniquement à la fin, quand plus rien ne doit changer
AVEC_CV = True               # False seulement si Common Voice n'a pas pu être préparé (notebook 03b)
assert GPU_APPROUVE and HOURS_BUDGET, "Entraînement GPU non approuvé : ne pas continuer"
assert ETAPE in ("essai", "entrainement"), ETAPE
assert ETAPE == "entrainement" or (HOURS_BUDGET <= 1.0 and not EVALUER_TEST), "Essai : 1 h de GPU au plus, sans test"

class EssaiTermine(Exception):
    """Arrêt volontaire : ce n'est pas une erreur."""

assert drive_usage_gb() + 0.6 <= 10.4, "Budget Drive (§4.5) dépassé : s'arrêter et le signaler"
!pip -q install soundfile librosa "datasets>=3" pyarrow pyyaml scipy
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
assert DEVICE == "cuda", "Activer un GPU : Exécution > Modifier le type d'exécution"
!nvidia-smi --query-gpu=name,memory.total --format=csv
'''),
    embed_modules(STT_MODULES),
    md("## 1. Données vérifiées : MLS, FLEURS, Common Voice et phrases du domaine"),
    code(r'''
from dataclasses import replace
import random
from voice_secretary.data_prep import stt_data as D
from voice_secretary.training.stt_train import (GPUClock, LazyAudioDataset, Trainer, TrainConfig, data_fingerprint,
                                                check_resume, epoch_batches, export_best, measure_speed, plan_steps,
                                                verified_info, write_json)
from voice_secretary.stt.scratch_model import STTConfig
from datasets import Audio, load_dataset

MLS, MLS_MAN = DRIVE / "data" / "mls_plan_b", MANIFESTS / "mls_plan_b"
FLEURS_MAN = D.read_csv(MANIFESTS / "fleurs" / "fleurs_fr_fr.csv")
FLEURS_REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
CV = DRIVE / "data" / "common_voice_fr"
DOMAINE = DRIVE / "data" / "domaine"         # facultatif : manifest.csv (fichier, texte, locuteur, jeu) + WAV
LOCUTEURS_DU_BANC = {"L01"}                  # voix du banc d'évaluation (tools/record_eval.py) : jamais apprises

def fleurs(split):
    rows = load_dataset("google/fleurs", "fr_fr", split=split, revision=FLEURS_REV, cache_dir=str(LOCAL / "hf"))
    out = D.load_fleurs(rows.cast_column("audio", Audio(decode=False)), FLEURS_MAN, split)
    assert len(out) == D.COUNTS[split], (split, len(out))
    return out

def dataset(rows):
    return LazyAudioDataset([(r["audio"], r["texte"]) for r in rows], [r["duree"] for r in rows])

v = D.load_validation()
train_rows = D.load_mls_train(MLS, MLS_MAN) + fleurs("train")
val_rows = D.validation_sets(D.load_mls_split(MLS, MLS_MAN, "dev"), fleurs("validation"), v)
if AVEC_CV:
    assert (CV / "manifest_parts.json").exists(), "Common Voice absent : exécuter le notebook 03b (ou AVEC_CV = False)"
    cv = json.loads((CV / "manifest_parts.json").read_text(encoding="utf-8"))
    train_rows += D.load_parts(CV / "train", cv["train"])
    val_rows["cv_dev"] = D.load_parts(CV / "dev", cv["dev"])
if (DOMAINE / "manifest.csv").exists():
    dom = D.load_domain(DOMAINE, LOCUTEURS_DU_BANC, D.bench_texts())
    train_rows += dom["train"]
    if dom["validation"]:
        val_rows["domaine"] = dom["validation"]
BANC = D.bench_texts()
before = len(train_rows)
train_rows = [r for r in D.clean_train(train_rows) if D.normalized(r["texte"]) not in BANC]
train_rows, n_overlap = D.drop_overlap(train_rows, val_rows)   # audit R2/R3 : une source peut recouper une autre
print(f"Écartés de train car recoupant une validation : {n_overlap}")
D.check_no_leak(train_rows, val_rows)                         # contrôle final, inchangé
SELECT_ON = tuple(k for k in val_rows if k != "mls_dev")       # validations les plus proches d'un appel
train = dataset(train_rows)
val = {k: (lambda ds: [ds[i] for i in range(len(ds))])(dataset(rows)) for k, rows in val_rows.items()}
PROBE = [train[i] for i in random.Random(42).sample(range(len(train)), min(200, len(train)))]
DATA_ID = data_fingerprint([[r["id"], r["texte"], r["duree"]] for r in train_rows],
                           {k: [[r["id"], r["texte"]] for r in rows] for k, rows in val_rows.items()})
short = sum(d < 3 for d in train.durations)
print(f"train : {len(train)} exemples ({before - len(train)} écartés), {sum(train.durations) / 3600:.2f} h, "
      f"{short} de moins de 3 s")
print("validation :", {k: len(x) for k, x in val.items()}, "| choix du meilleur sur", SELECT_ON,
      "| empreinte", DATA_ID[:16])
'''),
    md("## 2. Jalon M0 : sur-apprentissage de 20 phrases réelles (vérifie aussi la lecture des nouvelles données)"),
    code(r'''
M0_MAX_WER = 0.3
CKPT = DRIVE / "checkpoints" / "stt_scratch_v2"
clock = GPUClock(DRIVE / "checkpoints" / "gpu_stt_v2.json", HOURS_BUDGET)
print(f"GPU : {clock.hours:.2f} h consommées sur {HOURS_BUDGET} h")
m0_file = CKPT / "m0.json"
if not (m0_file.exists() and json.loads(m0_file.read_text())["data_id"] == DATA_ID):
    m0 = [train[i] for i in random.Random(42).sample(range(len(train)), 20)]
    m0_cfg = TrainConfig(lr=1e-3, batch_seconds=200, max_epochs=300, eval_every_steps=100, save_every_steps=10**9,
                         save_every_minutes=10**6, augment=False, schedule="constant")
    shutil.rmtree(LOCAL / "m0", ignore_errors=True)
    with clock:
        m0_trainer = Trainer(LOCAL / "m0", STTConfig(), m0_cfg, device=DEVICE)
        r = m0_trainer.fit(m0, m0, clock=clock)
        diag = m0_trainer.diagnose(m0)
    print("M0 :", r)
    print(f"Diagnostic (poids finaux) : WER {diag['wer']:.3f}, CER {diag['cer']:.3f}, blancs {diag['blancs']:.2f}, "
          f"sorties vides {diag['sorties_vides']}/20")
    write_json(CKPT / "m0_diagnostic.json", {"data_id": DATA_ID, "resultat": r, **diag})     # avant l'assertion
    assert r["best_wer"] < M0_MAX_WER, "M0 NON ATTEINT : s'arrêter et envoyer l'affichage"
    write_json(m0_file, {"data_id": DATA_ID, "wer": r["best_wer"]})
print("M0 atteint :", json.loads(m0_file.read_text()))
'''),
    md("## 3. Vitesse (variations comprises) et reprise réelles → nombre de pas"),
    code(r'''
REPRENDRE_DE = DRIVE / "models" / "stt_scratch"          # modèle actuel, appris de zéro (50 000 pas)
INIT_SHA = "62f8c94de45ab4014c8396c7f05b5f0802daed9cac0340ede9a0a0fef70c0270"   # model_sha256 de son config.json
BASE = TrainConfig(lr=5e-4, batch_seconds=160, max_epochs=20, wave_augment=True, init_sha256=INIT_SHA,
                   select_on=SELECT_ON)
WORKERS = min(4, max(1, (os.cpu_count() or 2) - 1))    # fils qui préparent les lots (Colab : 2 cœurs → 1)
GPU = torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu"
plan_file, speed_file = CKPT / "plan.json", CKPT / "vitesse.json"

def measured():
    """Mesure déjà faite, sur les mêmes données et le même GPU."""
    d = json.loads(speed_file.read_text()) if speed_file.exists() else {}
    return d if (d.get("data_id"), d.get("gpu")) == (DATA_ID, GPU) else None

if not plan_file.exists() and not measured():
    for name in ("vitesse", "reprise"):
        shutil.rmtree(LOCAL / name, ignore_errors=True)
    with clock:
        step_s, eval_s = measure_speed(train, train.durations, val, STTConfig(), BASE, DEVICE, LOCAL / "vitesse", clock,
                                       workers=WORKERS)
        pairs = check_resume(train, train.durations, STTConfig(), BASE, DEVICE, LOCAL / "reprise", clock)
    write_json(speed_file, {"data_id": DATA_ID, "gpu": GPU, "s_par_pas": step_s, "s_par_validation": eval_s,
                            "pas_par_epoque": len(epoch_batches(train.durations, BASE, 0)), "pertes_reprise": pairs,
                            "memoire_gpu_go": torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else 0})

if ETAPE == "essai":
    m = measured()
    print(json.dumps(m, ensure_ascii=False, indent=1))
    print(f"GPU consommé jusqu'ici : {clock.hours:.2f} h (compté dans tout budget ci-dessous)")
    for h in (3, 4, 6, 8, 10):
        try:
            k = plan_steps(h - clock.hours, m["s_par_pas"], m["s_par_validation"], m["pas_par_epoque"], BASE,
                           reserve_h=0.8)
            print(f"plafond {h} h → {k} pas, {k / m['pas_par_epoque']:.1f} époques")
        except RuntimeError as e:
            print(f"plafond {h} h → {e}")
    raise EssaiTermine("ESSAI TERMINÉ (arrêt volontaire). Envoyer l'affichage ci-dessus ; ne rien lancer d'autre.")

if not plan_file.exists():
    m = measured()
    write_json(plan_file, {**m, "max_steps": plan_steps(clock.remaining, m["s_par_pas"], m["s_par_validation"],
                                                        m["pas_par_epoque"], BASE, reserve_h=0.8)})
plan = json.loads(plan_file.read_text())
assert plan["data_id"] == DATA_ID, "Les données ont changé depuis le calcul du planning : s'arrêter et le signaler"
print(plan, f"→ {plan['max_steps'] / plan['pas_par_epoque']:.1f} époques")
'''),
    md("## 4. Réentraînement (départ depuis le modèle actuel, reprenable, budget plafonné)"),
    code(r'''
trainer = Trainer(CKPT, STTConfig(), replace(BASE, max_steps=plan["max_steps"]), device=DEVICE, data_id=DATA_ID,
                  workers=WORKERS)
if not trainer.resume():
    trainer.start_from(REPRENDRE_DE / "model.pt")
with clock:
    result = trainer.fit(train, val, durations=train.durations, clock=clock, reserve_h=0.6, probe=PROBE)
print(result, f"\nGPU : {clock.hours:.2f} h | Drive : {drive_usage_gb():.2f} Go")
'''),
    md("## 5. Export séparé et comparaison avec le modèle de départ (mêmes validations)"),
    code(r'''
MODEL = DRIVE / "models" / "stt_scratch_v2"
assert MODEL != REPRENDRE_DE
print("Meilleur modèle :", export_best(CKPT, MODEL))
cmp_file = CKPT / "comparaison_v1_v2.json"
best = verified_info(CKPT / "best.pt")
if not (cmp_file.exists() and json.loads(cmp_file.read_text())["sha256_v2"] == best["sha256"]):
    shutil.rmtree(LOCAL / "v1", ignore_errors=True)
    with clock:
        v1 = Trainer(LOCAL / "v1", STTConfig(), BASE, device=DEVICE, log=lambda m: None)
        v1.start_from(REPRENDRE_DE / "model.pt")
        r1 = v1.evaluate(val)
    write_json(cmp_file, {"sha256_v2": best["sha256"], "pas_v2": best["step"], "selection": list(SELECT_ON),
                          "jeux": {k: {"wer_v1": r1["jeux"][k]["wer"], "wer_v2": best["val_jeux"][k]} for k in val}})
for k, x in json.loads(cmp_file.read_text())["jeux"].items():
    print(f"{k:20} WER v1 {x['wer_v1']:.3f} → v2 {x['wer_v2']:.3f}")
print("À copier dans le dépôt local : models/stt_scratch_v2/ (model.pt + config.json). models/stt_scratch reste intact.")
'''),
    md("## 6. Test final – une seule fois (`EVALUER_TEST`)\n\n"
       "FLEURS test puis MLS test, comme pour le premier modèle. Scratch v2 et whisper-base dans les mêmes conditions."),
    code(r'''
if not EVALUER_TEST:
    print("Test final NON exécuté (EVALUER_TEST = False).")
else:
    import transformers
    from voice_secretary.evaluation.stt_final import open_final_test, run_final
    from voice_secretary.stt.scratch_stt import ScratchSTT
    from voice_secretary.stt.whisper_stt import WhisperSTT
    RESULT = MANIFESTS / "stt_test_final_v2.json"
    assert clock.remaining >= 0.5, "Budget GPU insuffisant pour le test final (0,5 h réservée) : accord nécessaire"

    def tick():
        clock.tick()
        assert clock.remaining > 0, "Budget GPU épuisé pendant le test : s'arrêter et le signaler (reprise possible)"

    sha = open_final_test(CKPT, MODEL, RESULT)                       # verrou écrit AVANT de lire le test
    sets = {"fleurs_test": fleurs("test"), "mls_test": D.load_mls_split(MLS, MLS_MAN, "test")}
    WHISPER_REV = "e37978b90ca9030d5170a5c07aadb050351a65bb"
    models = {"stt-scratch": lambda: ScratchSTT(checkpoint=MODEL, device=DEVICE),
              "whisper-base": lambda: WhisperSTT("whisper-base", device=DEVICE, revision=WHISPER_REV)}
    info = {"machine": torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu", "torch": torch.__version__,
            "transformers": transformers.__version__, "whisper_revision": WHISPER_REV, "fleurs_revision": FLEURS_REV}
    with clock:
        report = run_final(models, sets, sha, CKPT / "test_final", RESULT, info, tick)
    print(json.dumps(report, ensure_ascii=False, indent=1))
'''),
]


# ====================================================================== Kaggle (variante du 04b + transfert)
KAGGLE_DATASET = "voicesecretary-stt-v2"

KAGGLE_SETUP = r'''
# --- Configuration Kaggle ---------------------------------------------------------------
# Entrées (lecture seule) : le dataset Kaggle privé du projet, ajouté avec « Add Input ».
# Sorties : /kaggle/working/VoiceSecretary, conservées avec la version du notebook (« Save Version »).
import os, shutil, json, hashlib, time
from pathlib import Path
INPUT = Path("/kaggle/input")
trouves = sorted(INPUT.glob("**/VoiceSecretary/manifests"))
assert len(trouves) == 1, f"Ajouter le dataset Kaggle du projet (« Add Input ») : dossiers VoiceSecretary trouvés {trouves}"
SOURCE = trouves[0].parent                       # données, manifests et modèle actuel : jamais modifiés
DONNEES = SOURCE / "data"
DRIVE = Path("/kaggle/working/VoiceSecretary")   # même rôle que le dossier Drive du notebook Colab
MANIFESTS = DRIVE / "manifests"
LOCAL = Path("/tmp/work")                        # disque temporaire de la session
LOCAL.mkdir(parents=True, exist_ok=True)
for rel in ("manifests", "checkpoints/stt_scratch_v2", "checkpoints/gpu_stt_v2.json"):   # état de l'essai Colab
    src, dst = SOURCE / rel, DRIVE / rel
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)
assert MANIFESTS.exists(), f"manifests absent du dataset Kaggle ({SOURCE})"

def drive_usage_gb(path=DRIVE):
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e9

def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while (b := f.read(chunk)):
            h.update(b)
    return h.hexdigest()

print("Entrées :", SOURCE)
print(f"Sorties : {DRIVE} ({drive_usage_gb():.2f} Go)")
!df -h /kaggle/working | tail -1
'''

KAGGLE_SUBS = [
    ('MLS, MLS_MAN = DRIVE / "data" / "mls_plan_b"', 'MLS, MLS_MAN = DONNEES / "mls_plan_b"'),
    ('CV = DRIVE / "data" / "common_voice_fr"', 'CV = DONNEES / "common_voice_fr"'),
    ('DOMAINE = DRIVE / "data" / "domaine"', 'DOMAINE = DONNEES / "domaine"'),
    ('REPRENDRE_DE = DRIVE / "models" / "stt_scratch"', 'REPRENDRE_DE = SOURCE / "models" / "stt_scratch"'),
    ("Path('/content/vs')", "Path('/tmp/vs')"),
    ("sys.path.insert(0, '/content/vs')", "sys.path.insert(0, '/tmp/vs')"),
    ('"Activer un GPU : Exécution > Modifier le type d\'exécution"', '"Activer un GPU : Settings > Accelerator > GPU T4"'),
]


def kaggle_variant(cells: list[dict], subs: list[tuple[str, str]]) -> list[dict]:
    """Mêmes cellules, seuls les chemins changent ; chaque remplacement doit s'appliquer."""
    used, out = {a: 0 for a, _ in subs}, []
    for c in cells:
        if c["cell_type"] != "code":
            out.append(c)
            continue
        src = "".join(c["source"])
        for a, b in subs:
            used[a] += src.count(a)
            src = src.replace(a, b)
        out.append(code(src))
    missing = [a for a, n in used.items() if not n]
    assert not missing, f"Remplacements Kaggle sans effet : {missing}"
    return out


NB04B_KAGGLE = [
    md(r'''
# 04b (Kaggle) – Réentraînement du STT « from scratch » à partir du modèle actuel

**⚠️ Seuil d'approbation** : entraînement GPU, **même budget** que la version Colab (`gpu_stt_v2.json`, repris de l'essai). Par défaut, « Tout exécuter » **s'arrête à la première cellule de configuration**.

Même notebook que `04b_stt_scratch_v2.ipynb` (cellules identiques, générées par `tools/make_notebooks.py`) ; **seuls les chemins changent** :
- **entrées en lecture seule** : le dataset Kaggle privé du projet (`manifests`, `data/mls_plan_b`, `data/common_voice_fr`, `models/stt_scratch`, état de l'essai), préparé par `04k_transfert_kaggle.ipynb` ;
- **sorties** : `/kaggle/working/VoiceSecretary` (`checkpoints/stt_scratch_v2`, `models/stt_scratch_v2`), à rapatrier sur Drive avec le même notebook de transfert.

Réglages Kaggle avant de lancer :
- **Accelerator : GPU T4** (la vitesse mesurée sur Colab, aussi sur T4, est alors réutilisée ; sur un autre GPU elle est remesurée automatiquement) ;
- **Internet : activé** (FLEURS est téléchargé depuis Hugging Face, révision fixée) ;
- lancer avec **Save Version → Save & Run All (Commit)** : l'exécution continue sans navigateur ouvert (12 h au plus) et les sorties sont conservées.
'''),
    code(KAGGLE_SETUP),
    *kaggle_variant(NB04B[2:], KAGGLE_SUBS),
]

NB04K = [
    md(r'''
# 04k – Transfert Drive ↔ Kaggle pour le réentraînement (Colab **sans GPU**)

**⚠️ Seuil d'approbation** : envoi des données du projet vers un dataset **privé** du compte Kaggle de l'équipe, puis retour des résultats. Aucun GPU, aucun entraînement.

- **A. Envoyer** (`ENVOYER = True`) : vérifie puis emballe dans un seul zip `manifests`, `data/mls_plan_b`, `data/common_voice_fr`, `models/stt_scratch` (SHA-256 vérifié), l'état de l'essai (`checkpoints/stt_scratch_v2`, `gpu_stt_v2.json`) et `data/domaine` s'il existe, puis crée le dataset Kaggle privé `voicesecretary-stt-v2`. Les checkpoints du premier modèle ne sont pas envoyés.
- **B. Rapatrier** (`RAPATRIER = True`, après l'exécution Kaggle) : télécharge les sorties de la version Kaggle et les copie sur Drive (`models/stt_scratch_v2`, `checkpoints/stt_scratch_v2`, `gpu_stt_v2.json`). Ce qui existait déjà est **déplacé** dans `sauvegardes/avant_kaggle_…`, jamais supprimé. `models/stt_scratch` n'est jamais touché.
- **Clé API Kaggle** : saisie masquée (`getpass`), gardée en mémoire pour la session, jamais écrite (ni `kaggle.json`, ni le notebook).
'''),
    code(COMMON_SETUP),
    code(r'''
ENVOYER = False              # A : Drive → dataset Kaggle privé
RAPATRIER = False            # B : sorties Kaggle → Drive (après « Save & Run All » sur Kaggle)
NOUVELLE_VERSION = False     # A : True si le dataset existe déjà (nouvelle version au lieu d'une création)
KERNEL = ""                  # B : fin de l'adresse du notebook Kaggle, par exemple "mon-nom/04b-kaggle"
INIT_SHA = "62f8c94de45ab4014c8396c7f05b5f0802daed9cac0340ede9a0a0fef70c0270"   # modèle actuel (models/stt_scratch)
DATASET = "voicesecretary-stt-v2"
assert ENVOYER or RAPATRIER, "Choisir ENVOYER ou RAPATRIER"
!pip -q install kaggle
'''),
    code(r'''
# Identifiants Kaggle : la clé est saisie masquée et n'est écrite nulle part.
from getpass import getpass
KAGGLE_USER = input("Nom d'utilisateur Kaggle : ").strip()
os.environ["KAGGLE_USERNAME"] = KAGGLE_USER
os.environ["KAGGLE_KEY"] = getpass("Clé API Kaggle (saisie masquée) : ").strip()
assert KAGGLE_USER and os.environ["KAGGLE_KEY"], "Identifiants Kaggle incomplets"
print("Identifiants reçus pour", KAGGLE_USER)
'''),
    md("## A. Envoyer les données vers un dataset Kaggle privé"),
    code(r'''
import zipfile
OBLIGATOIRE = ["manifests", "data/mls_plan_b", "data/common_voice_fr", "models/stt_scratch"]
FACULTATIF = ["data/domaine", "checkpoints/stt_scratch_v2", "checkpoints/gpu_stt_v2.json"]
PAQUET = LOCAL / "kaggle_dataset"

def fichiers(rel):
    p = DRIVE / rel
    return [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())

if not ENVOYER:
    print("A non demandé (ENVOYER = False).")
else:
    manque = [r for r in OBLIGATOIRE if not (DRIVE / r).exists()]
    assert not manque, f"Absents de Drive : {manque}"
    modele = DRIVE / "models" / "stt_scratch"
    cfg = json.loads((modele / "config.json").read_text(encoding="utf-8"))
    assert sha256(modele / "model.pt") == cfg["model_sha256"] == INIT_SHA, "models/stt_scratch n'est pas le modèle attendu"
    cv = json.loads((DRIVE / "data/common_voice_fr/manifest_parts.json").read_text(encoding="utf-8"))
    for split in ("train", "dev"):
        for m in cv[split]:
            p = DRIVE / "data/common_voice_fr" / split / m["fichier"]
            assert p.exists() and p.stat().st_size == int(m["octets"]), f"{p} absente ou incomplète"
    choisis = OBLIGATOIRE + [r for r in FACULTATIF if (DRIVE / r).exists()]
    liste = [f for r in choisis for f in fichiers(r)]
    total = sum(f.stat().st_size for f in liste)
    print(f"{len(liste)} fichiers, {total / 1e9:.2f} Go :", choisis)
    assert shutil.disk_usage(LOCAL).free > total * 1.2, "Espace disque insuffisant sur Colab"
    shutil.rmtree(PAQUET, ignore_errors=True)
    PAQUET.mkdir(parents=True)
    with zipfile.ZipFile(PAQUET / "VoiceSecretary.zip", "w", zipfile.ZIP_STORED) as z:   # parquet/mp3 déjà compressés
        for f in liste:
            z.write(f, "VoiceSecretary/" + f.relative_to(DRIVE).as_posix())
    with zipfile.ZipFile(PAQUET / "VoiceSecretary.zip") as z:
        assert z.testzip() is None and len(z.namelist()) == len(liste), "Zip incomplet"
    (PAQUET / "dataset-metadata.json").write_text(json.dumps(
        {"title": DATASET, "id": f"{KAGGLE_USER}/{DATASET}", "licenses": [{"name": "other"}]}), encoding="utf-8")
    print(f"Zip prêt : {(PAQUET / 'VoiceSecretary.zip').stat().st_size / 1e9:.2f} Go. Envoi vers Kaggle (privé)…")
    if NOUVELLE_VERSION:
        !kaggle datasets version -p "{PAQUET}" -m "04b : données du réentraînement" -r skip
    else:
        !kaggle datasets create -p "{PAQUET}" -r skip
    print("Vérifier sur kaggle.com/datasets (onglet Your Work) que le dataset est bien privé et que le traitement est terminé.")
'''),
    md("## B. Rapatrier les sorties de la version Kaggle sur Drive"),
    code(r'''
A_RAPATRIER = ["models/stt_scratch_v2", "checkpoints/stt_scratch_v2", "checkpoints/gpu_stt_v2.json"]
SORTIE = LOCAL / "kaggle_sortie"
if not RAPATRIER:
    print("B non demandé (RAPATRIER = False).")
else:
    assert KERNEL.count("/") == 1, 'Renseigner KERNEL, par exemple "mon-nom/04b-kaggle"'
    shutil.rmtree(SORTIE, ignore_errors=True)
    SORTIE.mkdir(parents=True)
    !kaggle kernels output "{KERNEL}" -p "{SORTIE}"
    racines = sorted(SORTIE.glob("**/VoiceSecretary"))
    assert len(racines) == 1, f"Sorties Kaggle introuvables ou ambiguës : {racines}"
    recu = racines[0]
    presents = [r for r in A_RAPATRIER if (recu / r).exists()]
    assert presents, "Aucune sortie d'entraînement dans la version Kaggle"
    v2 = recu / "models" / "stt_scratch_v2"
    if v2.exists():
        info = json.loads((v2 / "config.json").read_text(encoding="utf-8"))
        assert "model_sha256" not in info or sha256(v2 / "model.pt") == info["model_sha256"], "model.pt v2 corrompu"
    sauvegarde = DRIVE / "sauvegardes" / time.strftime("avant_kaggle_%Y%m%d_%H%M%S")
    for rel in presents:
        assert not rel.startswith("models/stt_scratch/"), rel
        cible = DRIVE / rel
        if cible.exists():                                   # déplacé, jamais supprimé
            (sauvegarde / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(cible), str(sauvegarde / rel))
        cible.parent.mkdir(parents=True, exist_ok=True)
        (shutil.copytree if (recu / rel).is_dir() else shutil.copy2)(recu / rel, cible)
        print("copié :", rel)
    print("Ancien contenu déplacé dans :", sauvegarde if sauvegarde.exists() else "(rien à déplacer)")
    print(f"Drive : {drive_usage_gb():.2f} Go")
'''),
]


def main() -> None:
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in (("03_stt_data_prep.ipynb", NB03), ("04_stt_scratch_train.ipynb", NB04),
                        ("05_tts_data_prep.ipynb", NB05), ("03b_stt_common_voice.ipynb", NB03B),
                        ("04b_stt_scratch_v2.ipynb", NB04B),
                        ("04b_stt_scratch_v2_kaggle.ipynb", NB04B_KAGGLE), ("04k_transfert_kaggle.ipynb", NB04K)):
        (NB_DIR / name).write_text(json.dumps(notebook(cells), ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                                   newline="\n")
        print("écrit :", NB_DIR / name)


if __name__ == "__main__":
    main()
