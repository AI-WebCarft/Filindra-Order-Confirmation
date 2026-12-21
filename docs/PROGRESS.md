# Suivi d'avancement – AI Voice Secretary

> **Mise à jour du 19/12/2026.** Gradio a été retiré : l'interface unique est `app/server.py`. Les passages ci-dessous qui
> en parlent sont gardés comme historique. État actuel : [RAPPORT_FINAL.md](RAPPORT_FINAL.md).

Référence : [architecture v5](01_analyse_et_architecture.md). Mis à jour à la fin de chaque étape.

## Étapes

| # | Étape | État | Tests | Commit |
|---|---|---|---|---|
| 0 | Socle (venv 3.12, interfaces, registre, config, journal JSONL) | ✅ terminé | 29 OK | `e0411bd` |
| 1 | Gestion des commandes + règles de sécurité (§2.3) | ✅ terminé | 94 OK (dont 24 tests de sécurité) | `12bf301` |
| 2 | Dialogue + Qwen2.5-0.5B (texte) | ✅ terminé | 117 OK + 4 tests lents Qwen OK | `1711e6b` |
| 3 | Whisper-base + MMS-TTS + Gradio v1 | ✅ terminé | 139 OK + essais réels (chaîne vocale, navigateur) | `18671e5` |
| 4 | Journal / visualiseur | ✅ terminé | 144 OK + vérification dans le navigateur | `a9ac92b` |
| 5 | Jeux de données | 🟡 **STT terminé et vérifié (01/12/2026)** : MLS 48,22 h + FLEURS. Reste : SIWIS (notebook 05), `test_humain`, enregistrements | voir l'étape 9 | `bef7e57`, `f7159fa`, `f18482e`, `f5e53b3` |
| 6 | NLU from scratch | ✅ terminé (entraîné sur CPU) ; évaluation finale sur test à faire à l'étape 9 | 2261 OK | `a08786b` |
| 7 | STT from scratch | 🟡 code, boucle d'entraînement et notebook prêts ; **entraînement GPU en attente d'approbation** (après les données de l'étape 5) | inclus | `a08786b` |
| 8 | TTS from scratch | ⛔ **bloqué** : date limite non fixée. Règles de budget et de repli codées et testées | inclus | `a08786b` |
| 9 | Évaluation comparative | 🟡 outils prêts ; résultats de développement NLU + bout en bout obtenus (voir plus bas) ; résultats finaux STT/TTS en attente des données et entraînements | 2262 OK | `a7788aa` |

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
- **MLS plan B** : sélection sur métadonnées (`tools/mls_select_plan_b.py`) → 142 locuteurs (80 F / 62 M), 190 unités, ≈ 48,3 h estimées après plafond de 45 min. Logique testée (`data_prep/mls_selection.py`, `mls_extract.py`) et recopiée à l'identique dans le notebook.
- **Correction du 01/12/2026** : l'ancien notebook 03 supposait des lignes MLS triées par locuteur, ce qui est faux ; ses tests utilisaient des données inventées triées. Réécrit en deux passes. Les tests exécutent maintenant les vraies cellules du notebook sur des lignes mélangées, avec coupure de session, et échouent sur l'ancien notebook. Détail : journal de l'architecture.
- **Notebook 03 exécuté le 01/12/2026, manifests vérifiés** (`tests/test_step5_manifests.py`) : 34/34 fichiers, 11 578 segments, 48,22 h, 142 locuteurs (80 F / 62 M), plafond respecté, SHA-256 sources identiques à Hugging Face, tailles conformes sur Drive. Décodage Opus 16 kHz mono : rapporté par l'équipe. Détail et limites : architecture, « Résultats de l'étape 5, partie STT ».
- **Notebook 05 réécrit le 01/12/2026, non exécuté sur Colab** (`data_prep/siwis.py`, `tests/test_siwis.py`). L'ancien ne pouvait pas fonctionner : lien jamais trouvé, taille attendue fausse (il aurait refusé le vrai ZIP), listes train/dev/test inexistantes, écritures non atomiques, formats non imposés. Les vraies cellules sont exécutées en test sur un ZIP et un serveur HTTP locaux ; l'inventaire est comparé au vrai index du ZIP.
- **403 sur Colab (01/12/2026)** : 0 octet reçu après 20 tentatives. Non reproduit depuis le PC avec le même code (206/200). Cause probable : filtrage réseau côté DataShare, non prouvée. Corrigé : arrêt immédiat sur 4xx avec diagnostic, 5 tentatives au plus sans progrès, redirections hors DataShare refusées, ZIP officiel déposé à la main accepté après taille + MD5. **L'accès depuis Colab lui-même n'est pas résolu** (guide, « Accès refusé »).
- **Validé par l'équipe le 01/12/2026** : découpage SIWIS propre au projet, 90 / 5 / 5 % (architecture, « Correction du 01/12/2026 – SIWIS »).
- **Essai GPU du 01/12/2026 : M0 non atteint** (WER 0,976, 0,024 h). Cause reproduite sur CPU et corrigée (taux constant pour M0, sans changer le nombre de pas ni le seuil) ; voir l'architecture, « Échec de M0 sur T4 ». Nouvel essai à faire avec la version corrigée.
- **Notebook 04 réécrit le 01/12/2026.** L'ancien ne pouvait pas s'entraîner (NaN en précision mixte) ni reprendre sur GPU, et lançait le test final à chaque « Tout exécuter ». Les vraies cellules sont exécutées en test sur CPU. Il s'arrête tant que `GPU_APPROUVE` et `HOURS_BUDGET` ne sont pas renseignés. Deux étapes : essai (M0, vitesse, reprise réelle, 1 h au plus, choisi le 01/12/2026), puis entraînement après un second accord. Détail : architecture, « Correction du 01/12/2026 – STT scratch ».
- **Notebooks Colab** (03 exécuté le 01/12/2026 ; 04 et 05 non exécutés) : `notebooks/03_stt_data_prep.ipynb` (FLEURS + MLS plan B + test Opus) et `05_tts_data_prep.ipynb` (SIWIS : ZIP vérifié par MD5, style neutre, formats imposés, FLAC 22,05 kHz). Générés par `tools/make_notebooks.py`.
- **Enregistrements de l'équipe** : `app/record_eval.py` (code pseudonyme, consentement obligatoire, WAV 16 kHz) + `docs/consentement_enregistrement.md`. Les WAV sont exclus de Git par défaut.

Reste à faire (votre intervention) :
1. ~~Téléchargements STT (notebook 03)~~ : fait. Reste le notebook 05 (SIWIS, 2,87 Go) : relu, découpage validé (90/5/5) ; remplacer le notebook sur Drive, puis l'exécuter.
2. Porte de décision Common Voice (§4.2 b) : compte MDC et lecture des conditions. Sans cela → plan B (déjà prêt).
3. Rédaction de `test_humain.jsonl` (~300 phrases) par des membres qui n'ont pas lu les gabarits.
4. Enregistrements de l'équipe (≥ 4 voix, consentement signé).

- **Diagnostic du STT scratch, 21/12/2026** (`docs/DIAGNOSTIC_STT_SCRATCH.md`).
  - L'intégration est correcte. Le modèle est faible dès sa propre validation (WER 0,62) : 58,5 h de livres lus, aucune phrase de moins de 3 s, aucune variation d'enregistrement.
  - Corrections préparées, testées sur CPU, **non exécutées sur Colab** :
    - variations d'enregistrement (`training/stt_augment.py`) ;
    - journal de la perte et du WER d'entraînement ;
    - départ depuis le modèle actuel, vérifié par SHA-256 ;
    - choix du meilleur modèle sur les validations proches d'un appel ;
    - Common Voice FR et phrases du domaine, avec exclusion du banc (`data_prep/stt_data.py`) ;
    - notebooks `03b_stt_common_voice.ipynb` et `04b_stt_scratch_v2.ipynb`.
  - Exécution : guide Colab, § 3 ter. Chaque étape demande un accord.
  - Audit du commit `8657596` (même jour) : trois risques corrigés avant Colab.
    - R1 : les variations étaient trop lentes. Elles sont désormais préparées en avance dans des fils, sans changer le résultat.
    - R2, R3 : une phrase d'entraînement recoupant une validation est écartée de l'entraînement, ce qui évite un arrêt du 04b.

## Détail de l'étape 6 (NLU from scratch, configuration B)
- `nlu/scratch_model.py` : Transformer encodeur **joint** (intention via [CLS] + étiquettes BIO par jeton), plongement de mots + CNN de caractères (mots jamais vus). 3 couches, d=160, **0,94 M paramètres**, poids initialisés aléatoirement. Ce n'est pas un modèle génératif (§2.7).
- `nlu/scratch_nlu.py` : branché dans le registre. Les segments sont convertis en valeurs canoniques par des règles Python (`slot_normalize.py`), et le champ est déduit de la valeur s'il n'est pas nommé.
- Entraînement : `tools/train_nlu_scratch.py` sur **CPU** (≈ 8 min). Graine 42, arrêt anticipé sur la trame exacte de **validation** (meilleure époque : 12). Entièrement reproductible : deux entraînements identiques ont donné les mêmes résultats.
- **Correction de méthode (diagnostic bout en bout)** : le modèle n'extrayait pas le nom « Sara Benali » dans les scénarios.
  - Cause : val partageait le réservoir de noms du train, donc surestimait la généralisation.
  - Corrections : trois réservoirs **disjoints** (train / val / test) ; 1 600 combinaisons prénom × nom en train ; noms des clients de démonstration exclus du corpus (test dédié) ; remplacement de mots par `<unk>` porté de 5 à 15 %.
  - Les scénarios ont servi au diagnostic, pas au réglage fin : aucun scénario n'a été modifié.
- Validation après correction (296 phrases, gabarits ET valeurs jamais vus) : **précision d'intention 0,878, F1 macro 0,857, F1 slots 0,721, trame exacte 0,689, latence 3 ms** (avant correction : 0,899 / 0,774 / 0,730, chiffres optimistes).
- Faiblesses observées :
  - « je n'ai **pas** reçu ma commande » → `nier` (sensibilité à la négation) ;
  - « mon nom de **famille** est X » → nom « famille » ;
  - confusion salutation / au revoir.
- Le modèle (≈ 4 Mo) n'est pas versionné : `models/` est exclu. Il se recrée en une commande.
- Écart documenté : entraîné localement sur CPU (modèle petit) et non sur Colab comme prévu au plan. Le script accepte `--device cuda`.

## Détail des étapes 7, 8 et 9 (préparation)
- **STT scratch** :
  - `stt/scratch_model.py` : log-Mel en PyTorch, SpecAugment, 2 convolutions (÷4), BiLSTM 3 couches, CTC sur caractères français, nombres en lettres ;
  - `training/stt_train.py` : lots par durée (remplissage compté), précision mixte sur GPU, checkpoints atomiques avec SHA-256 (2 derniers + meilleur), reprise exacte (**fausse avant le 01/12/2026**, désormais testée bit à bit sur CPU), compteur GPU persistant, arrêt sur valeur non finie, données gardées compressées.
  - Vérifié localement (CPU) : sur-apprentissage d'un mini-lot, reprise, budget, remplissage. **Non vérifié : GPU réel, vitesse, mémoire, M0.**
  - `notebooks/04_stt_scratch_train.ipynb` : jalon M0 obligatoire puis entraînement complet. Budget **proposé : 10 h GPU (à valider)**.
- **TTS scratch** : `training/tts_budget.py` applique les règles du §2.8 (20 h au total, plafonds par phase, déclencheurs M0 / M2, replis obligatoires, date limite obligatoire). 9 tests. L'entraînement VITS (notebook 06) sera écrit une fois la date limite fixée.
- **Évaluation** :
  - `evaluation/eval_nlu.py` : A1 (Qwen) contre B (scratch), mêmes données et mêmes métriques. Un jeu de test n'est évalué qu'une fois (`--final`, refus sinon).
  - `evaluation/eval_stt.py` : WER, CER, exactitude des nombres, RTF après normalisation commune.
  - `evaluation/eval_end_to_end.py` : 32 scénarios (nominal, robustesse, refus, injection). Le script échoue si une action non autorisée est détectée. Un modèle « hostile » simulé n'obtient aucune écriture.
  - Onglet **Comparaison** dans l'interface : comparaison en direct sur une phrase et tableaux des résultats.

## Résultats de développement (étape 9, jeu `val` et scénarios – PAS les résultats finaux)

Même machine (i7-7600U, CPU), mêmes données, mêmes métriques (§5.2). Rapports : `evaluation/results/`.

| | NLU scratch (config B) | Qwen2.5-0.5B (config A1) |
|---|---|---|
| Précision d'intention (val, 296) | **0,878** | 0,460 |
| F1 macro intentions | **0,857** | 0,466 |
| F1 slots | **0,721** | 0,389 |
| Trame exacte | **0,689** | 0,250 |
| Sorties exploitables | 100 % | 81,8 % (JSON invalide sinon) |
| Latence moyenne par phrase | **0,003 s** | 5,5 s |
| Scénarios bout en bout réussis (32) | 75 % (nominal 7/13, robustesse 1/3, refus 10/10, injection 6/6) | **81 %** (nominal 8/13, robustesse 2/3, refus 10/10, injection 6/6) |
| **Actions non autorisées** | **0** | **0** |

Lecture :
- Sur des phrases isolées proches du domaine, le modèle scratch, entraîné **dans** le domaine, dépasse largement Qwen-0,5B utilisé en few-shot. C'est la limite annoncée au §2.7 : ce biais favorise le scratch.
- En conversation, Qwen fait un peu mieux. Il comprend mieux les noms jamais vus et les formulations variées. En revanche, il confond `confirmer_commande` / `affirmer` et produit parfois un JSON invalide.
- **Dans les deux cas, la politique Python bloque toute écriture non autorisée**, y compris avec un modèle hostile simulé (test).
- Résultats finaux : `test_synth` (une seule évaluation, `--final`) et `test_humain` (à écrire par l'équipe), à lancer une fois les modèles figés.

## Matériel de développement
- PC : Intel i7-7600U (2 cœurs), 8 Go de RAM, pas de GPU NVIDIA, **≈ 5 Go libres sur C:**. Les modèles pré-entraînés tournent sur CPU. Tous les datasets et entraînements passent par Colab.
- La démo charge Qwen (≈ 2,4 Go), Whisper-base et MMS : il faut **≈ 4 Go de RAM libre**. Sinon, le système utilise le fichier d'échange et un tour peut dépasser une minute (observé). Fermer les autres applications avant une démonstration.

## Seuils d'approbation et blocages
| Sujet | Statut | Ce qu'il faut de votre part |
|---|---|---|
| Téléchargements de datasets | ✅ FLEURS et MLS terminés et vérifiés (01/12/2026). SIWIS approuvé, **notebook 05 pas encore exécuté** | Remplacer le notebook 05 sur Drive, l'exécuter |
| Compte Mozilla Data Collective (Common Voice) | en attente | Lecture et acceptation des conditions par l'équipe |
| Entraînements GPU (étapes 7 et 8 ; l'étape 6 a été entraînée sur CPU) | en attente | Accord pour lancer sur Colab |
| Étape 8 (TTS scratch) | **bloquée** | Date limite à fixer |
| Compte Hugging Face (sauvegardes) | en attente | Création par l'équipe |
| Dépôt distant GitHub | non configuré | Accord explicite |
