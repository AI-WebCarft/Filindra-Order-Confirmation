# AI Voice Secretary

Assistant vocal **en français** pour la gestion de commandes e-commerce (projet académique) : confirmer, annuler ou modifier une commande fictive et répondre aux questions des clients.

Pipeline : **STT → compréhension (NLU/LLM) → gestionnaire de dialogue (Python, seul décideur) → TTS**, avec pour chaque module un modèle pré-entraîné et un modèle entraîné de zéro, interchangeables.

L'analyse, l'architecture et le plan de développement sont dans [docs/01_analyse_et_architecture.md](docs/01_analyse_et_architecture.md).

## Avancement

| Étape | Contenu | État |
|---|---|---|
Suivi détaillé : [docs/PROGRESS.md](docs/PROGRESS.md).

## Installation (Python 3.11 ou 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
```

Le Python par défaut de la machine n'est pas utilisé : le projet vit dans son propre environnement `.venv`.
PyTorch s'installe en version CPU : `pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu`.

## Lancer la démonstration

```powershell
.\.venv\Scripts\python.exe -X utf8 app\server.py
```

Puis ouvrir <http://127.0.0.1:7860>. Viser 2 Go de RAM libre. L'application fonctionne hors ligne : les modèles Whisper-base
et Pocket TTS (voix Estelle) doivent déjà être dans le cache Hugging Face, et les modèles From Scratch dans `models/`.
Identité de démonstration (fictive) : commande `1042`, `Sara Benali`, code postal `20250`.

| Configuration | Transcription | Compréhension | Voix |
|---|---|---|---|
| A (par défaut) | `stt-scratch` | `nlu-scratch` | `pocket-tts-estelle` |
| B (référence) | `whisper-base` | `nlu-scratch` | `pocket-tts-estelle` |

Outils internes : `tools\chat_cli.py` (conversation au clavier), `tools\journal.py` (relire un appel),
`tools\reset_orders.py --oui` (remettre les commandes à zéro). Résultats et limites : [docs/RAPPORT_FINAL.md](docs/RAPPORT_FINAL.md).

## Structure

```
configs/        configuration (modèles par défaut, chemins, audio)
data/           données légères versionnées (commandes fictives, FAQ, corpus NLU, manifests)
src/voice_secretary/
  stt/ nlu/ tts/      interfaces (base.py) puis implémentations
  dialogue/           état du dialogue et règles de sécurité
  orders/             commandes fictives (SQLite)
  registry.py         choix des modèles par leur nom
  logging_utils.py    journal d'événements JSONL
app/            application : serveur (server.py), API (api/), assistante (agent/), interface (web/)
notebooks/      entraînements et préparation des données (Google Colab)
evaluation/     scripts et scénarios d'évaluation
models/         checkpoints (non versionnés)
tests/          tests pytest
```

## Données et licences

Aucun fichier audio de dataset n'est versionné dans ce dépôt. Seuls les manifests (identifiants, durées, transcriptions) le sont. Les attributions complètes sont dans la section 4.6 du document d'architecture.

- **Multilingual LibriSpeech (MLS)**, Pratap et al., 2020 – CC BY 4.0 – <https://creativecommons.org/licenses/by/4.0/>
- **FLEURS**, Conneau et al. – CC BY 4.0
- **SIWIS French Speech Synthesis Database**, Honnet et al., University of Edinburgh DataShare, DOI 10.7488/ds/1705 – CC BY 4.0
- **Common Voice** (si utilisé) – CC0-1.0
- Modèle **facebook/mms-tts-fra** – CC-BY-NC 4.0 (usage non commercial)
- **Pocket TTS** (Kyutai) – code MIT ; modèle français et voix **Estelle** – CC BY 4.0, attribution : Kyutai (<https://huggingface.co/kyutai/pocket-tts-without-voice-cloning>). Voix de l'agente par défaut depuis le 20/12/2026 ; installée par `pip install --no-deps pocket-tts==4.0.1 sentencepiece==0.2.3`, modèle `french` (≈ 220 Mo) dans le cache Hugging Face local. MMS reste disponible (`tts: mms-tts-fra`).
