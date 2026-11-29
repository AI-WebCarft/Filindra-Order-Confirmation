# Suivi d'avancement – AI Voice Secretary

Référence : [architecture v5](01_analyse_et_architecture.md). Mis à jour à la fin de chaque étape.

## Étapes

| # | Étape | État | Tests | Commit |
|---|---|---|---|---|
| 0 | Socle (venv 3.12, interfaces, registre, config, journal JSONL) | ✅ terminé | 29 OK | `e0411bd` |
| 1 | Gestion des commandes + règles de sécurité (§2.3) | ✅ terminé | 94 OK (dont 24 tests de sécurité) | `12bf301` |
| 2 | Dialogue + Qwen2.5-0.5B (texte) | ✅ terminé | 117 OK + 4 tests lents Qwen OK | `1711e6b` |
| 3 | Whisper-base + MMS-TTS + Gradio v1 | ✅ terminé | 139 OK + essais réels (chaîne vocale, navigateur) | `18671e5` |
| 4 | Journal / visualiseur | ✅ terminé | 144 OK + vérification dans le navigateur | `a9ac92b` |
| 5 | Jeux de données | 🟡 partie locale terminée ; **téléchargements Colab en attente d'approbation** | 2215 OK (corpus, nombres, sélection MLS) | *(ce commit)* |
| 6 | NLU from scratch | à faire | – | – |
| 7 | STT from scratch | à faire (entraînement GPU soumis à approbation) | – | – |
| 8 | TTS from scratch | **bloqué** : date limite non fixée | – | – |
| 9 | Évaluation comparative | à faire | – | – |

## Détail de l'étape 1
- Données fictives : `data/orders/orders_seed.json` (30 clients, 60 commandes, tous les statuts, graine 42, générées par `tools/generate_orders_seed.py`), FAQ `data/faq/faq_fr.json` (10 entrées).
- `orders/` : modèles, matrice de transitions (`rules.py`, source unique), stockage SQLite avec journal d'audit, FAQ.
- `dialogue/policy.py` : les 6 contrôles du §2.3. Le modèle propose ; Python vérifie l'identité, le statut, le changement et la confirmation explicite, puis délivre l'approbation exigée par `OrderStore.apply`.
- Tests de sécurité obligatoires : modification sans identité, commande d'un autre client, commande expédiée, « oui » sans action en attente, injection de requête, verrouillage après 3 échecs, slots invalides, défense en profondeur du stockage. Résultat : **0 écriture non autorisée**.
- Écart documenté : ajout du slot `article` (§2.4).

## Détail de l'étape 2
- `nlu/schema.py` : extraction et validation strictes du JSON produit par le modèle. Intention hors liste → rejet. Slot hors liste → ignoré. Valeurs d'identité absentes du message du client → retirées (anti-hallucination).
- `nlu/qwen_nlu.py` : Qwen2.5-0.5B-Instruct sur CPU, décodage glouton, 14 exemples few-shot (`data/nlu/fewshot_qwen.jsonl`), **cache du préfixe fixe** (latence divisée par 2 à 4).
- `dialogue/manager.py` : texte → modèle → politique → réponse. Modes « templates » (configs A1/B) et « generative » (config A2, retour au gabarit en cas d'échec). Journal JSONL complet.
- `dialogue/templates.py` : une réponse française pour chaque type de décision. `app/chat_cli.py` : conversation au clavier ou rejouée depuis un fichier.
- Essai réel (`evaluation/scenarios/annulation_reference.txt`, CPU i7-7600U) : scénario §2.5 complet réussi, injection refusée, **3 à 10 s par tour**.
- Faiblesses réelles de Qwen-0.5B observées et corrigées côté validation (sans affaiblir la sécurité) : numéro non numérique inventé, valeurs recopiées de la phrase précédente sur « oui je confirme », slot hors liste.
- ⚠️ Règle pour l'étape 5 : les 14 phrases de `fewshot_qwen.jsonl` sont des exemples d'**entraînement**. Elles ne doivent apparaître dans aucun jeu de test.

## Détail de l'étape 3
- `stt/whisper_stt.py` (whisper-base, option small ; français forcé, décodage glouton), `tts/mms_tts.py` (mms-tts-fra ; graine fixe, découpage en phrases, lecture de « € » et des heures), `audio.py` (mono, rééchantillonnage librosa, lecture/écriture).
- `pipeline.py` : audio → STT → **normalisation des nombres dictés** (« 1000 42 » → 1042, « 20 250 » → 20250, identique pour tous les STT) → dialogue → TTS. Une panne du TTS n'interrompt pas le dialogue.
- `service.py` + `app/gradio_app.py` : choix des 3 modèles et du mode de réponse, micro ou texte, transcription, proposition du modèle, décision Python, état de sécurité, commande, journal d'audit, temps de calcul. Une base en mémoire par conversation. Repli automatique sur le modèle pré-entraîné si un modèle scratch n'est pas disponible. Lancement : `.venv\Scripts\python.exe app\gradio_app.py` (local uniquement, 127.0.0.1:7860).
- Vérifié dans le navigateur : conversation, réponse vocale, panneaux remplis. Chaîne vocale complète testée avec les vrais modèles (`tools/smoke_voice_pipeline.py`) : environ 1,5 s (STT) + 3 à 9 s (Qwen) + 3 à 6 s (TTS) par tour.
- Corrections issues des essais réels :
  - redemande ciblée de la valeur mal comprise (ex. code postal), en gardant les autres informations bien formées ;
  - comparaison de noms tolérante aux variantes d'orthographe du STT (Sarah/Sara, Ben Ali/Benali). Le n° de commande et le code postal restent exigés à l'identique.
- **Limites observées** (à mesurer à l'étape 9 sur de vrais enregistrements) : whisper-base transcrit mal des nombres dictés par une voix de synthèse (« vingt mille deux cent cinquante » → 2250, chiffres un par un → « 2.0 de 5.0 »).
- Écarts documentés :
  - torchaudio n'existe pas pour torch 2.15 : librosa et soundfile le remplacent ;
  - quantification int8 de Qwen essayée puis abandonnée (le modèle ne produit plus de JSON valide).

## Détail de l'étape 4
- `log_viewer.py` : relecture des journaux JSONL par tour (STT brut et normalisé, proposition du modèle, décision Python, écriture, réponse, latences), résumé (intentions, décisions, sorties invalides, actions, latences moyennes) et tableau des tours. Les latences aberrantes (> 600 s, ex. mise en veille du PC) sont exclues des moyennes et comptées à part.
- Onglet « Journal » de l'interface : choix de la session, détails « le modèle propose / Python décide », événements bruts, rafraîchissement automatique facultatif. Lecture seule.
- Bogues réels corrigés grâce aux tests : le message d'accueil n'était pas journalisé ; les événements STT étaient rattachés au tour précédent. Les journaux écrits avant ce commit gardent ce décalage.

## Détail de l'étape 5
Réalisé sans aucun téléchargement de données audio :
- **Nombres français** (`text/numbers.py`) : chiffres ↔ lettres de 0 à 999 999, testés sur un aller-retour complet. Ils servent au corpus, à la normalisation équitable du WER (§5.2) et au NLU scratch.
- **Corpus NLU** : 241 gabarits (`data/nlu/templates_fr.yaml`) → **7 985 train / 296 val / 256 test_synth**, graine 42, découpage par gabarit, valeurs réservées au test, variations « style STT » (minuscules, nombres en lettres, hésitations), BIO cohérent, manifest avec SHA-256. Guide d'annotation et protocole `test_humain` dans `data/nlu/README.md`.
- **MLS plan B** : sélection sur métadonnées (`tools/mls_select_plan_b.py`) → 142 locuteurs (80 F / 62 M), 190 unités, ≈ 48,3 h estimées après plafond de 45 min. Logique d'application exacte du plafond testée (`data_prep/mls_selection.py`) et recopiée à l'identique dans le notebook.
- **Notebooks Colab** prêts (non exécutés) : `notebooks/03_stt_data_prep.ipynb` (FLEURS + MLS plan B + test Opus) et `05_tts_data_prep.ipynb` (SIWIS : inventaire du ZIP, style neutre, contrôle des formats, 22,05 kHz). Générés par `tools/make_notebooks.py`.
- **Enregistrements de l'équipe** : `app/record_eval.py` (code pseudonyme, consentement obligatoire, WAV 16 kHz) + `docs/consentement_enregistrement.md`. Les WAV sont exclus de Git par défaut.

Reste à faire (votre intervention) :
1. **Approbation des téléchargements** et compte Google dédié (15 Go libres), puis exécution des notebooks 03 et 05 sur Colab (≈ 20 Go transférés pour le STT, 2,67 Go pour SIWIS).
2. Porte de décision Common Voice (§4.2 b) : compte MDC et lecture des conditions. Sans cela → plan B (déjà prêt).
3. Rédaction de `test_humain.jsonl` (~300 phrases) par des membres qui n'ont pas lu les gabarits.
4. Enregistrements de l'équipe (≥ 4 voix, consentement signé).

## Matériel de développement
- PC : Intel i7-7600U (2 cœurs), 8 Go de RAM, pas de GPU NVIDIA, **≈ 5 Go libres sur C:**. Les modèles pré-entraînés tournent sur CPU. Tous les datasets et entraînements passent par Colab.
- La démo charge Qwen (≈ 2,4 Go), Whisper-base et MMS : il faut **≈ 4 Go de RAM libre**. Sinon, le système utilise le fichier d'échange et un tour peut dépasser une minute (observé). Fermer les autres applications avant une démonstration.

## Seuils d'approbation et blocages
| Sujet | Statut | Ce qu'il faut de votre part |
|---|---|---|
| Téléchargements de datasets (FLEURS, MLS, SIWIS, Common Voice) sur Colab / Drive | en attente (étape 5) | Accord + compte Google dédié (15 Go libres) |
| Compte Mozilla Data Collective (Common Voice) | en attente | Lecture et acceptation des conditions par l'équipe |
| Entraînements GPU (étapes 6 à 8) | en attente | Accord pour lancer sur Colab |
| Étape 8 (TTS scratch) | **bloquée** | Date limite à fixer |
| Compte Hugging Face (sauvegardes) | en attente | Création par l'équipe |
| Dépôt distant GitHub | non configuré | Accord explicite |
