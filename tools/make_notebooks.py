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


def main() -> None:
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in (("03_stt_data_prep.ipynb", NB03), ("04_stt_scratch_train.ipynb", NB04),
                        ("05_tts_data_prep.ipynb", NB05)):
        (NB_DIR / name).write_text(json.dumps(notebook(cells), ensure_ascii=False, indent=1) + "\n", encoding="utf-8",
                                   newline="\n")
        print("écrit :", NB_DIR / name)


if __name__ == "__main__":
    main()
