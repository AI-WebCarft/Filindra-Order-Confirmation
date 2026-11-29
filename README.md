# AI Voice Secretary

Assistant vocal **en français** pour la gestion de commandes e-commerce (projet académique) : confirmer, annuler ou modifier une commande fictive et répondre aux questions des clients.

Pipeline : **STT → compréhension (NLU/LLM) → gestionnaire de dialogue (Python, seul décideur) → TTS**, avec pour chaque module un modèle pré-entraîné et un modèle entraîné de zéro, interchangeables.

L'analyse, l'architecture et le plan de développement sont dans [docs/01_analyse_et_architecture.md](docs/01_analyse_et_architecture.md).

## Avancement

| Étape | Contenu | État |
|---|---|---|
| 0 | Socle : environnement, interfaces, registre, configuration, journal JSONL | terminé (29 tests OK) |
| 1 à 9 | Voir le plan (Partie 3 du document) | à faire |

## Installation (Python 3.11 ou 3.12)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest
```

Le Python par défaut de la machine n'est pas utilisé : le projet vit dans son propre environnement `.venv`.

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
app/            interface Gradio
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
