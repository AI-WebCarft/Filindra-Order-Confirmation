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

**⚠️ Seuil d'approbation** : téléchargement du ZIP officiel de **2,67 Go** depuis Edinburgh DataShare sur le disque de Colab.
Références : §2.8, §4.2 d, §4.5. Licence CC BY 4.0 (attribution §4.6).

Étapes : liste des fichiers du ZIP **sans extraire** → vérification de la correspondance parties ↔ styles et du contenu de `lists/` → extraction du seul style neutre → contrôle des formats (44,1 kHz mono 16 bits attendus) → rééchantillonnage 22,05 kHz en FLAC sur Drive → manifest. Le ZIP est supprimé à la fin.
'''),
    code(COMMON_SETUP),
    code(r'''
!pip -q install soundfile librosa
import re, zipfile, soundfile as sf, librosa, numpy as np, pandas as pd, requests
HANDLE = "https://datashare.ed.ac.uk/handle/10283/2353"
html = requests.get(HANDLE, timeout=60).text
links = sorted(set(re.findall(r'href="([^"]+)"[^>]*>[^<]*SiwisFrenchSpeechSynthesisDatabase\.zip', html)))
print(links)   # si vide : copier à la main le lien de téléchargement du ZIP depuis la page DataShare
'''),
    code(r'''
ZIP_URL = links[0] if links else "COLLER_ICI_LE_LIEN_DU_ZIP"
ZIP_URL = ZIP_URL if ZIP_URL.startswith("http") else "https://datashare.ed.ac.uk" + ZIP_URL
ZIP = LOCAL / "siwis.zip"
if not ZIP.exists():
    with requests.get(ZIP_URL, stream=True, timeout=120) as r:       # téléchargement en flux
        r.raise_for_status()
        with open(ZIP, "wb") as f:
            for chunk in r.iter_content(1 << 22):
                f.write(chunk)
size_gb = ZIP.stat().st_size / 1e9
print(f"{size_gb:.2f} Go (attendu : 2,67 Go)")
assert 2.5 < size_gb < 2.8, "taille inattendue : vérifier le lien"
'''),
    md("## 1. Inventaire du ZIP sans extraction (incertitudes n° 12 – Partie 6)"),
    code(r'''
z = zipfile.ZipFile(ZIP)
names = z.namelist()
wavs = [n for n in names if n.endswith(".wav")]
print(len(names), "fichiers,", len(wavs), "wav")
# Arborescence réelle (les noms de dossiers ne sont pas encore vérifiés : on les affiche d'abord)
dirs = pd.Series([n.rsplit("/", 1)[0] for n in names if "/" in n]).value_counts()
print(dirs.head(30))
inv = pd.DataFrame({"chemin": wavs})
inv["fichier"] = inv.chemin.str.rsplit("/", n=1).str[-1]
inv["partie"] = inv.chemin.str.extract(r"(?i)part[_ ]?(\d)")[0]
inv["style"] = inv.fichier.str.extract(r"^(neut|emph|expr)_")[0]
inv["type"] = inv.fichier.str.extract(r"^(?:neut|emph|expr)_(parl|book|siwis|sus|chap)")[0]
print(inv.groupby(["partie", "style", "type"], dropna=False).size())
lists = [n for n in names if "/lists/" in n and not n.endswith("/")]
print(lists)
'''),
    code(r'''
# Contenu des listes officielles train/dev/test
def read_list(name):
    return [l.strip() for l in z.read(name).decode("utf-8", "replace").splitlines() if l.strip()]
official = {Path(n).stem: read_list(n) for n in lists}
for k, v in official.items():
    print(k, len(v), v[:3])
'''),
    md("## 2. Extraction du style neutre (parties 1 à 3) et contrôle des formats"),
    code(r'''
neutral = inv[(inv["style"] == "neut") & (inv["type"] != "chap")]
if inv["partie"].notna().any():
    neutral = neutral[neutral["partie"].isin(["1", "2", "3"])]   # partie 5 = autre locuteur (README)
else:
    print("⚠️ Parties non détectées dans les chemins : vérifier à la main qu'aucun fichier de la partie 5 "
          "(autre locuteur) n'est inclus avant de continuer.")
assert len(neutral) > 0, "Sous-ensemble neutre vide : adapter les filtres à l'arborescence affichée ci-dessus"
print(len(neutral), "fichiers neutres retenus")
SRC = LOCAL / "siwis_neut"
for n in neutral.chemin:
    z.extract(n, SRC)
infos = [sf.info(str(SRC / n)) for n in neutral.chemin]
fmt = pd.Series([(i.samplerate, i.channels, i.subtype) for i in infos]).value_counts()
print(fmt)                                    # attendu : (44100, 1, 'PCM_16')
neutral = neutral.assign(duree_s=[i.duration for i in infos])
print(f"Durée neutre : {neutral.duree_s.sum() / 3600:.2f} h (estimation officielle ≈ 9h10)")
'''),
    code(r'''
# Texte associé (encodage à vérifier : UTF-8 puis Latin-1)
# Les .txt sont retrouvés par NOM de fichier (le chemin exact du dossier texte n'est pas supposé)
txt_by_stem = {Path(n).stem: n for n in names if n.endswith(".txt") and "/lists/" not in n}
missing = [p for p in neutral.chemin if Path(p).stem not in txt_by_stem]
print(f"{len(missing)} wav sans texte associé (exclus)", missing[:3])
neutral = neutral[[Path(p).stem in txt_by_stem for p in neutral.chemin]]
def read_text(wav_path):
    raw = z.read(txt_by_stem[Path(wav_path).stem])
    for enc in ("utf-8", "latin-1"):
        try:
            return raw.decode(enc).strip(), enc
        except UnicodeDecodeError:
            pass
neutral[["texte", "encodage"]] = [read_text(p) for p in neutral.chemin]
print(neutral.encodage.value_counts())
neutral = neutral[neutral.duree_s <= 10.0]       # segments ≤ 10 s (§2.8)
print(len(neutral), "segments ≤ 10 s,", f"{neutral.duree_s.sum() / 3600:.2f} h")
'''),
    md("## 3. Rééchantillonnage 22,05 kHz → FLAC sur Drive, manifest, suppression du ZIP"),
    code(r'''
OUT = DRIVE / "data" / "siwis_neut_22k"
OUT.mkdir(parents=True, exist_ok=True)
for p in neutral.chemin:
    y, sr = sf.read(str(SRC / p))
    y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=22050)
    sf.write(str(OUT / (Path(p).stem + ".flac")), y, 22050, subtype="PCM_16")
def split_of(stem):
    for k, v in official.items():
        if any(stem in x for x in v):
            return k
    return "hors_liste"
neutral["split_officiel"] = [split_of(Path(p).stem) for p in neutral.chemin]
(MANIFESTS / "siwis").mkdir(exist_ok=True)
neutral.drop(columns=["chemin"]).to_csv(MANIFESTS / "siwis" / "siwis_neut_manifest.csv", index=False)
print(neutral.split_officiel.value_counts(), f"Drive : {drive_usage_gb():.2f} Go")
ZIP.unlink(); shutil.rmtree(SRC)
'''),
]


STT_MODULES = [
    "voice_secretary/__init__.py",
    "voice_secretary/text/__init__.py", "voice_secretary/text/normalize.py", "voice_secretary/text/numbers.py",
    "voice_secretary/evaluation/__init__.py", "voice_secretary/evaluation/stt_metrics.py",
    "voice_secretary/stt/__init__.py", "voice_secretary/stt/base.py", "voice_secretary/stt/scratch_model.py",
    "voice_secretary/training/__init__.py", "voice_secretary/training/stt_train.py",
]

NB04 = [
    md(r'''
# 04 – Entraînement du STT « from scratch » (CNN + BiLSTM + CTC)

**⚠️ Seuil d'approbation** : entraînement GPU sur Colab. À lancer seulement après accord, et après le notebook 03 (données sur Drive).

- **Budget GPU** : `HOURS_BUDGET` ci-dessous. L'architecture v5 ne fixe de budget que pour le TTS. Pour le STT, **10 h** sont proposées, à valider par l'équipe. L'entraînement s'arrête proprement à ce plafond.
- **Jalon M0** (obligatoire avant le long entraînement) : sur-apprentissage de 20 phrases réelles → doit atteindre WER < 0,3 sur ces mêmes phrases. Sinon, corriger les données avant tout.
- **Checkpoints** : sur Drive, toutes les 2 000 pas ou 30 min ; 2 derniers + le meilleur (WER de validation). **Reprise automatique** si la session est coupée : relancer simplement les cellules.
- Code : modules du dépôt recopiés à l'identique (testés localement : `tests/test_scratch_stt.py`, `tests/test_stt_training.py`).
'''),
    code(COMMON_SETUP),
    code(r'''
!pip -q install soundfile librosa "datasets>=3" pyarrow
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
assert DEVICE == "cuda", "Activer un GPU : Exécution > Modifier le type d'exécution"
!nvidia-smi --query-gpu=name,memory.total --format=csv
HOURS_BUDGET = 10.0          # ⚠️ proposition, à valider par l'équipe
'''),
    embed_modules(STT_MODULES),
    md("## 1. Données (gardées compressées en mémoire, décodées lot par lot)"),
    code(r'''
import io, numpy as np, pandas as pd, random
from voice_secretary.training.stt_train import LazyAudioDataset, Trainer, TrainConfig, export_best
from voice_secretary.stt.scratch_model import STTConfig, text_to_targets

MLS = DRIVE / "data" / "mls_plan_b"
parts = sorted(MLS.glob("part-*.parquet"))
assert parts, "Exécuter d'abord le notebook 03"
mls = pd.concat([pd.read_parquet(p, columns=["id", "audio", "audio_duration", "transcript"]) for p in parts])
mls = mls[(mls.audio_duration <= 20.0)]
items = [(a["bytes"], t) for a, t in zip(mls.audio, mls.transcript)]
durations = mls.audio_duration.tolist()

from datasets import load_dataset, Audio
fleurs = load_dataset("google/fleurs", "fr_fr", revision="70bb2e84b976b7e960aa89f1c648e09c59f894dd",
                      cache_dir=str(LOCAL / "hf")).cast_column("audio", Audio(decode=False))
for ex in fleurs["train"]:
    items.append((ex["audio"]["bytes"], ex["transcription"]))
    durations.append(ex["num_samples"] / 16000)
train = LazyAudioDataset(items, durations)
print(f"train : {len(train)} exemples, {sum(durations) / 3600:.1f} h")

dev = pd.read_parquet(MLS / "dev.parquet", columns=["audio", "transcript"]).sample(150, random_state=42)
val_items = [(a["bytes"], t) for a, t in zip(dev.audio, dev.transcript)]
val_items += [(ex["audio"]["bytes"], ex["transcription"]) for ex in fleurs["validation"].select(range(150))]
val = [LazyAudioDataset(val_items, [0] * len(val_items))[i] for i in range(len(val_items))]
print("validation :", len(val), "exemples (MLS dev + FLEURS validation)")
'''),
    md("## 2. Jalon M0 : sur-apprentissage de 20 phrases réelles"),
    code(r'''
m0 = [train[i] for i in random.Random(42).sample(range(len(train)), 20)]
m0_trainer = Trainer(LOCAL / "m0", STTConfig(), TrainConfig(lr=1e-3, batch_seconds=200, max_epochs=300,
                     eval_every_steps=100, save_every_steps=10**9, augment=False), device=DEVICE)
r = m0_trainer.fit(m0, m0)
print("M0 :", r)
assert r["best_wer"] < 0.3, "M0 NON ATTEINT : vérifier les transcriptions, le décodage audio et la normalisation"
'''),
    md("## 3. Entraînement complet (reprenable, budget plafonné)"),
    code(r'''
CKPT = DRIVE / "checkpoints" / "stt_scratch"
trainer = Trainer(CKPT, STTConfig(), TrainConfig(lr=1e-3, batch_seconds=160, max_epochs=40), device=DEVICE)
trainer.resume()
result = trainer.fit(train, val, hours_budget=HOURS_BUDGET, durations=train.durations)
print(result, f"Drive : {drive_usage_gb():.2f} Go")
'''),
    md("## 4. Export du meilleur modèle (poids seuls) et évaluation finale sur le benchmark commun"),
    code(r'''
export_best(CKPT, DRIVE / "models" / "stt_scratch")
print("À copier dans le dépôt local : models/stt_scratch/ (model.pt + config.json)")

from voice_secretary.evaluation.stt_metrics import score, number_accuracy
from voice_secretary.stt.scratch_model import load_checkpoint, greedy_decode
from voice_secretary.training.stt_train import collate_audio
model, meta = load_checkpoint(DRIVE / "models" / "stt_scratch")
model.to(DEVICE)
def transcribe_all(examples):
    hyps = []
    with torch.inference_mode():
        for i in range(0, len(examples), 16):
            wav, lengths, _, _ = collate_audio(examples[i:i + 16], DEVICE)
            lp, ol = model(wav, lengths)
            hyps += greedy_decode(lp.float().cpu(), ol.cpu())
    return hyps
test = [(ex["audio"]["bytes"], ex["transcription"]) for ex in fleurs["test"]]
test = [LazyAudioDataset(test, [0] * len(test))[i] for i in range(len(test))]
hyps = transcribe_all(test)
s = score([t for _, t in test], hyps)
report = {"modele": "stt-scratch", "jeu": "fleurs_fr_fr_test", "n": s.n, "wer": s.wer, "cer": s.cer,
          "exactitude_nombres": number_accuracy([t for _, t in test], hyps), "meta": meta}
(MANIFESTS / "stt_scratch_fleurs_test.json").write_text(json.dumps(report, ensure_ascii=False, indent=1))
print(report)
'''),
]


def main() -> None:
    NB_DIR.mkdir(exist_ok=True)
    for name, cells in (("03_stt_data_prep.ipynb", NB03), ("04_stt_scratch_train.ipynb", NB04),
                        ("05_tts_data_prep.ipynb", NB05)):
        (NB_DIR / name).write_text(json.dumps(notebook(cells), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print("écrit :", NB_DIR / name)


if __name__ == "__main__":
    main()
