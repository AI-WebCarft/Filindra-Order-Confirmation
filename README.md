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

## Parcours utilisateur

Captures de l'application réelle, avec des clients et des commandes fictifs. Ces parcours ont été saisis au clavier ;
l'agent suit les mêmes étapes à la voix, dont la transcription reste expérimentale.

### Confirmer une commande

<table>
  <tr>
    <td width="50%" valign="top"><img src="docs/captures/confirmation-1-accueil.jpg" alt="Écran d'accueil"><br><b>1. Accueil.</b> Le client démarre l'appel.</td>
    <td width="50%" valign="top"><img src="docs/captures/confirmation-2-identite.jpg" alt="Demande d'identité"><br><b>2. Identité.</b> L'assistante demande le numéro de commande, le nom et le code postal.</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><img src="docs/captures/confirmation-3-relecture.jpg" alt="Relecture des informations"><br><b>3. Relecture.</b> Les informations sont relues ; le client les valide avant toute vérification.</td>
    <td width="50%" valign="top"><img src="docs/captures/confirmation-4-question.jpg" alt="Question de confirmation"><br><b>4. Question.</b> L'identité est vérifiée. L'assistante demande un accord explicite.</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><img src="docs/captures/confirmation-5-confirmee.jpg" alt="Commande confirmée"><br><b>5. Action.</b> Après le « oui », la commande passe à « Confirmée ».</td>
    <td width="50%" valign="top"><img src="docs/captures/confirmation-6-resume.jpg" alt="Résumé de fin d'appel"><br><b>6. Résumé.</b> L'appel se termine par un récapitulatif.</td>
  </tr>
</table>

### Annuler une commande

<table>
  <tr>
    <td width="50%" valign="top"><img src="docs/captures/annulation-1-demande.jpg" alt="Demande d'annulation"><br><b>1. Demande.</b> L'annulation est comprise ; l'identité est d'abord vérifiée.</td>
    <td width="50%" valign="top"><img src="docs/captures/annulation-2-question.jpg" alt="Question avant l'annulation"><br><b>2. Question.</b> La commande est rappelée. Rien n'est encore annulé.</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><img src="docs/captures/annulation-3-annulee.jpg" alt="Commande annulée"><br><b>3. Action.</b> Après l'accord, la commande est annulée et le remboursement expliqué.</td>
  </tr>
</table>

### Modifier une adresse de livraison

<table>
  <tr>
    <td width="50%" valign="top"><img src="docs/captures/modification-1-question.jpg" alt="Demande de la nouvelle adresse"><br><b>1. Question.</b> Une fois l'identité vérifiée, l'assistante demande la nouvelle adresse.</td>
    <td width="50%" valign="top"><img src="docs/captures/modification-2-relecture.jpg" alt="Relecture de la nouvelle adresse"><br><b>2. Relecture.</b> L'adresse est relue et doit être confirmée.</td>
  </tr>
  <tr>
    <td width="50%" valign="top"><img src="docs/captures/modification-3-enregistree.jpg" alt="Adresse enregistrée"><br><b>3. Action.</b> La nouvelle adresse est enregistrée.</td>
  </tr>
</table>

### Quand l'action est refusée

<table>
  <tr>
    <td width="50%" valign="top"><img src="docs/captures/refus-commande-expediee.jpg" alt="Refus d'une commande expédiée"><br><b>Commande déjà expédiée.</b> L'annulation est refusée, avec une explication et la solution du retour.</td>
    <td width="50%" valign="top"><img src="docs/captures/acces-bloque.jpg" alt="Accès bloqué"><br><b>Trois identités incorrectes.</b> L'accès aux commandes est bloqué pour cet appel.</td>
  </tr>
</table>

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
