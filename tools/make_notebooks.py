"""Génère les notebooks Colab de l'étape 5 à partir de listes de cellules (contenu versionné et relisible).

Usage : .venv\\Scripts\\python.exe tools\\make_notebooks.py
⚠️ Les notebooks téléchargent des datasets : ils ne doivent être exécutés qu'après accord (seuil d'approbation).
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"
MLS_SELECTION_SOURCE = (ROOT / "src" / "voice_secretary" / "data_prep" / "mls_selection.py").read_text(encoding="utf-8")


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
NB03 = [
    md(r'''
# 03 – Préparation des données STT (FLEURS + MLS French, plan B)

**⚠️ Seuil d'approbation** : ce notebook télécharge ≈ 20 Go (MLS train 16,9 Go + FLEURS 2,9 Go), un fichier à la fois, sur le disque de Colab. Ne l'exécuter qu'après accord de l'équipe.

Références : architecture v5, §4.1, §4.2 a-c, §4.5, §5.1.
- **FLEURS `fr_fr`** : rien n'est stocké sur Drive (re-téléchargé à chaque session) ; on enregistre le manifest (ids, durées, transcriptions).
- **MLS French, plan B** : sélection équilibrée par locuteur (plafond de 45 min, graine 42) préparée par `tools/mls_select_plan_b.py`. Ici, on applique le plafond **exactement** sur les `audio_duration` réelles. On conserve l'audio **Opus d'origine** (sans conversion) sur Drive (≈ 0,8 Go estimés).
- Le notebook est **reprenable** : les shards déjà traités sont sautés (`shards.csv`).
'''),
    code(COMMON_SETUP),
    code(r'''
!pip -q install "datasets>=3" huggingface_hub pyarrow soundfile
import pyarrow.parquet as pq, pandas as pd, numpy as np, io, soundfile as sf
from huggingface_hub import hf_hub_download, list_repo_files
'''),
    md("## 1. FLEURS `fr_fr` (benchmark commun – test figé)"),
    code(r'''
from datasets import load_dataset
FLEURS_REV = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"   # révision figée (§4.2 a)
fleurs = load_dataset("google/fleurs", "fr_fr", revision=FLEURS_REV, cache_dir=str(LOCAL / "hf"))
rows = []
for split in ("train", "validation", "test"):
    # métadonnées seulement : la colonne audio est retirée pour ne pas décoder les 4 158 fichiers
    for ex in fleurs[split].remove_columns(["audio"]):
        rows.append({"split": split, "id": ex["id"], "num_samples": ex["num_samples"],
                     "duree_s": ex["num_samples"] / 16000, "genre": ex["gender"],
                     "transcription": ex["transcription"], "raw_transcription": ex["raw_transcription"]})
man = pd.DataFrame(rows)
(MANIFESTS / "fleurs").mkdir(exist_ok=True)
man.to_csv(MANIFESTS / "fleurs" / "fleurs_fr_fr.csv", index=False)
print(man.groupby("split")["duree_s"].agg(["count", "sum"]).assign(heures=lambda d: d["sum"] / 3600))
'''),
    md(r'''
## 2. MLS French – vérifications préalables (métadonnées, sans audio)
On vérifie que les lignes sont **triées par identifiant** (locuteur_livre_segment) : c'est ce qui permet de traiter un locuteur à la fois. Si ce n'est pas le cas, la cellule s'arrête et la méthode en deux passes (section 2 bis) s'applique.
'''),
    code(r'''
REPO, REV = "facebook/multilingual_librispeech", "2e83e61823b4c47dcbcb1980bb88601274127609"
cfg = json.loads((MANIFESTS / "mls_plan_b" / "selection_config.json").read_text())
assert cfg["revision"] == REV
CAP_S = cfg["plafond_minutes_par_locuteur"] * 60
plan = pd.read_csv(MANIFESTS / "mls_plan_b" / "chapitres_retenus.csv", dtype={"speaker_id": str, "chapter_id": str})
rank = {(r.speaker_id, r.chapter_id): r.ordre_tirage for r in plan.itertuples()}
train_files = sorted(f for f in list_repo_files(REPO, repo_type="dataset", revision=REV)
                     if f.startswith("french/train-"))
assert len(train_files) == 34, len(train_files)
print(len(plan), "unités candidates,", plan.speaker_id.nunique(), "locuteurs ; plafond", CAP_S / 60, "min")
'''),
    md(r'''
## 3. Extraction shard par shard (reprenable)
Pour chaque shard : téléchargement (≈ 0,5 Go) → lecture → lignes des unités candidates mises en **tampon par locuteur** → quand un locuteur est complet, plafond **exact** appliqué (ordre : rang de tirage de l'unité, puis n° de segment ; on garde tant que la somme des `audio_duration` reste ≤ plafond) → écriture des lignes retenues → suppression du shard.
'''),
    md("Logique de sélection : copie exacte de `src/voice_secretary/data_prep/mls_selection.py` (testée par `tests/test_mls_selection.py`)."),
    code(MLS_SELECTION_SOURCE),
    code(r'''
OUT = DRIVE / "data" / "mls_plan_b"            # audio Opus retenu (Parquet)
OUT.mkdir(parents=True, exist_ok=True)
COLS = ["id", "speaker_id", "chapter_id", "audio_duration", "transcript", "audio"]
selector = SpeakerCapSelector(rank, CAP_S)
shard_rows = []
# Remarque : la reprise après coupure suppose de rejouer depuis le début du locuteur ouvert ;
# en pratique, relancer cette cellule entière (les parts déjà écrites sont écrasées à l'identique).
for i, fname in enumerate(train_files):
    t0 = time.time()
    local = hf_hub_download(REPO, fname, repo_type="dataset", revision=REV, cache_dir=str(LOCAL / "hf"))
    table = pq.read_table(local, columns=COLS)
    rows = table.to_pandas().to_dict("records")
    for r in rows:
        r["shard"] = fname
    kept = selector.add_shard(rows)
    del rows, table
    if kept:
        pd.DataFrame(kept).to_parquet(OUT / f"part-{i:02d}.parquet", index=False)
    shard_rows.append({"fichier": fname, "octets": os.path.getsize(local), "sha256": sha256(local),
                       "lignes_retenues": len(kept)})
    pd.DataFrame(shard_rows).to_csv(MANIFESTS / "mls_plan_b" / "shards.csv", index=False)
    os.remove(local)                                # suppression immédiate du shard
    print(f"{fname}: {len(kept)} segments retenus, {time.time() - t0:.0f} s, Drive {drive_usage_gb():.2f} Go")
kept = selector.flush()                             # dernier locuteur
if kept:
    pd.DataFrame(kept).to_parquet(OUT / "part-last.parquet", index=False)
'''),
    md("## 4. Manifests de reproductibilité (§4.2 b)"),
    code(r'''
meta = pd.concat([pd.read_parquet(p, columns=["id", "speaker_id", "chapter_id", "audio_duration", "transcript", "shard"])
                  for p in sorted(OUT.glob("part-*.parquet"))])
d = MANIFESTS / "mls_plan_b"
meta.to_csv(d / "segments_selectionnes.csv", index=False)
per = meta.groupby("speaker_id")["audio_duration"].sum().div(60).rename("minutes").reset_index()
per = per.merge(plan.drop_duplicates("speaker_id")[["speaker_id", "gender"]], on="speaker_id")
per.to_csv(d / "totaux_par_locuteur.csv", index=False)
assert per.minutes.max() <= cfg["plafond_minutes_par_locuteur"] + 1e-6, "plafond dépassé"
heures = meta.audio_duration.sum() / 3600
(d / "RESUME.md").write_text(
    f"# MLS French – plan B\n\n- Heures retenues : {heures:.2f} h\n- Segments : {len(meta)}\n"
    f"- Locuteurs : {meta.speaker_id.nunique()} ({per.groupby('gender').size().to_dict()})\n"
    f"- Plafond : {cfg['plafond_minutes_par_locuteur']} min/locuteur, graine {cfg['seed']}, révision {REV}\n"
    f"- Date : {time.strftime('%Y-%m-%d')}\n- Attribution : MLS (Pratap et al., 2020), CC BY 4.0\n")
print((d / "RESUME.md").read_text(), f"Drive : {drive_usage_gb():.2f} Go")
'''),
    md("## 5. Décodage Opus et fréquence d'échantillonnage (à vérifier AVANT tout entraînement – §4.2 c)"),
    code(r'''
sample = pd.read_parquet(sorted(OUT.glob("part-*.parquet"))[0]).head(10)
for r in sample.itertuples():
    audio = r.audio
    data, sr = sf.read(io.BytesIO(audio["bytes"]))
    print(r.id, "sr =", sr, "canaux =", 1 if data.ndim == 1 else data.shape[1],
          f"durée décodée {len(data) / sr:.2f} s vs audio_duration {r.audio_duration:.2f} s")
# Si sf.read échoue : essayer `!apt -qq install ffmpeg` + librosa.load(io.BytesIO(...)) ; sinon conversion FLAC unique (§4.2 c).
'''),
    md("## 6. MLS dev / test (tests complémentaires, 2 × 157 Mo)"),
    code(r'''
for split in ("dev", "test"):
    local = hf_hub_download(REPO, f"french/{split}-00000-of-00001.parquet", repo_type="dataset",
                            revision=REV, cache_dir=str(LOCAL / "hf"))
    shutil.copy(local, OUT / f"{split}.parquet")
    pq.read_table(local, columns=["id", "speaker_id", "audio_duration", "transcript"]).to_pandas() \
      .to_csv(MANIFESTS / "mls_plan_b" / f"{split}_manifest.csv", index=False)
print(f"Drive : {drive_usage_gb():.2f} Go")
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
