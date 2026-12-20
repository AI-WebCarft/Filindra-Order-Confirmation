# Correction approfondie après les tests réels du 20/12/2026 – rapport

Branche `finalisation`, commits locaux `ffdac59` à celui de ce rapport. Rien n'a été poussé ni fusionné. L'ancien
projet Gradio (`C:\Users\pc\Documents\Voice Agent`) n'a pas été modifié. Aucun poids, aucun entraînement.

## A. Problèmes constatés (cause exacte)

| # | Symptôme réel | Cause |
|---|---|---|
| 1 | « Oui change le nom… » transformait une **annulation** en **modification** | Le mot « change » était relu comme une demande de modification, et la demande unique en attente était écrasée |
| 2 | Détails de modification demandés sur une commande **déjà annulée** | Les champs étaient demandés avant de vérifier le statut réel |
| 3 | Quatre annulations de la même commande | Bases SQLite en mémoire propres à chaque session (corrigé avant, par `14aefaf`) ; l'écriture n'était pas conditionnée au statut lu |
| 4 | « Sara Benali, Sara Benali » non reconnu | Le nom répété était compté deux fois et rejeté comme ambigu |
| 5 | « Non, c'est son mari » non compris | Ce cas n'était pas reconnu comme une réponse « non » |
| 6 | Pas d'interruption par la voix | Le micro était coupé pendant toute la voix de l'agente ; seuls un clic ou du texte interrompaient |
| 7 | Voix MMS au lieu d'Estelle | Estelle (Pocket TTS) n'était ni installée ni déclarée au registre |
| 8 | Accueil non conforme | L'ancien message d'accueil était toujours celui qui était prononcé |

## B. Corrections et fichiers

- **Intention gardée** (`app/agent/understanding.py`, `composer.py`, `conversation.py`) :
  - Corriger son nom ou son numéro ne remplace jamais la demande en cours.
  - Un mot d'action isolé fait demander « souhaitez-vous plutôt… ? ».
  - Un changement explicite (« finalement… ») est suivi.
- **Statut réel d'abord** (`src/voice_secretary/orders/rules.py`, `dialogue/policy.py`) :
  - Seules les modifications permises par le statut sont proposées.
  - Une commande annulée ou déjà confirmée est refusée avant toute question.
- **Écriture atomique** (`orders/store.py`, `orders/actions.py`) :
  - La mise à jour SQLite est conditionnée à l'ancien statut.
  - Un changement concurrent est signalé (`ConcurrentChangeError` → refus « commande modifiée ») et n'est jamais caché.
- **Accueil de Filindra** (`dialogue/templates.py`) : texte exact.
  - Après l'accueil : « oui » → vérification d'identité ; « non » → aucune information ; « pas disponible » → pas de faux rappel, horaires des conseillers.
  - Réponse ambiguë → demande de précision ; silence → relances limitées.
- **Voix Estelle** (`src/voice_secretary/tts/pocket_tts.py`, `registry.py`, `configs/config.yaml`, `app/agent/speech.py`, `voice.py`) :
  - Pocket TTS, voix Estelle, rendu « Proche et nette ».
  - Le texte est lu avec sa ponctuation, les chiffres en lettres.
  - 1,0 Go réservé au garde-fou RAM. MMS reste disponible, sans repli silencieux.
- **Barge-in réel** (`app/web/js/sound.js`, `vad.js`, `engine.js`, `app/api/calls.py`, `sessions.py`) :
  - Le micro écoute pendant la voix, derrière une porte anti-écho.
  - Une parole de plus de 350 ms coupe la voix et appelle `POST /api/sessions/{id}/cancel`.
  - Le serveur ne synthétise plus aucune phrase de cette réponse. Une décision déjà prise n'est jamais annulée.
  - La phrase captée part avec `heard=false` : un « oui » qui coupe une question ne confirme rien.
- **Banc STT sur votre voix** (`tools/record_eval.py --jeu stt`, `evaluation/eval_stt_synthetique.py --voix-reelle`) :
  - Enregistrement local des 36 phrases du banc (exclu de Git).
  - Mesures : WER, CER, identité exacte ou fausse, négations gardées, latence, RAM.
- **Documentation** : `docs/TESTS_REELS.md` (plan de validation au micro), `docs/SCRIPT_DEMO.md`, `README.md` (licence CC BY 4.0 de Kyutai).

## C. Tests

| Suite | Résultat |
|---|---|
| `pytest tests` (toute la suite) | 2739 réussis, 219 ignorés, 0 échec |
| `node --test tests/web` (moteur et détection de voix) | 30 / 30 |
| Non-régression A–S (`tests/test_non_regression_a_s.py`) | 13 réussis, plus 1 test lourd réussi avec `VS_TEST_ESTELLE=1` (vraie voix) |

Couverture A–S : `test_non_regression_a_s.py` couvre A–G, I, J, L, N, R et S. Les lettres H, K, M, O, P et Q sont
couvertes par les tests cités en tête de ce fichier.

## D. Tests réels : nature de chaque preuve

| Vérification | Nature |
|---|---|
| Parcours A–J, L, M, N par la vraie chaîne texte (NLU From Scratch réel, politique, SQLite) | Pipeline réel, sans audio |
| Accueil et un tour dans l'interface premium, navigateur intégré, saisie au clavier | Pipeline réel : la voix Estelle est **produite** et servie, mais pas écoutée par un humain |
| Voix Estelle par le même `Speaker` que le serveur | Pipeline réel ; l'écoute humaine reste à faire |
| Banc STT sur 36 phrases lues par Estelle | **Audio injecté** (voix de synthèse, pas un humain) |
| Barge-in (moteur, porte anti-écho, annulation serveur) | **Mock** (micro et lecteur simulés) |
| Panne TTS, mémoire insuffisante, coupure serveur | **Mock** (faux modèles) |
| Micro réel, accent réel, interruption réelle, écho des haut-parleurs | **Non testé** : `docs/TESTS_REELS.md` |

## E. Performances (PC de 8 Go, i7-7600U, 2 fils)

| Mesure | Valeur |
|---|---|
| Estelle : chargement | 6,8 s ; ≈ 0,9 Go |
| Estelle : premier son de l'accueil (chargement compris) / tour suivant | 9,0 s / 2,5 s (journal réel) |
| Estelle : accueil complet | 4 phrases, 14,3 s d'audio, synthétisé en 17,9 s |
| STT From Scratch : latence médiane / RAM | 0,11 s / 0,39 Go (phrases courtes) |
| Whisper-base : latence médiane / RAM / chargement | 1,89 s / 0,71 Go / 33 s |
| NLU From Scratch : latence médiane | ≈ 0,01 s |
| RAM libre après toute la suite de tests | 3,13 Go |

Banc STT sur les 36 phrases lues par Estelle (audio injecté, sans bruit) :

| Modèle | WER | Vides | N° exacts | N° faux | CP exacts | CP faux | Noms exacts | Noms faux | Négations |
|---|---|---|---|---|---|---|---|---|---|
| From Scratch | 0,61 | 13 | 5/7 | 0 | 2/9 | 0 | 2/10 | 1 | 1/3 |
| Whisper-base | 0,36 | 0 | 3/7 | 0 | 5/9 | **4** | 2/10 | **6** | 3/3 |

Le From Scratch refuse souvent (13 transcriptions vides), ce qui fait répéter. Whisper lit davantage de mots, mais
invente 10 identités fausses. La relecture de l'identité reste donc indispensable.

Le second débruitage côté serveur (après celui du navigateur) a été mesuré : il ne change rien sur un son propre. Il
est gardé tel quel en attendant la mesure sur vos enregistrements.

## F. Limites

- Le barge-in n'est **pas validé au micro**. L'écho dépend du matériel : un casque est plus sûr que les haut-parleurs du PC.
- Une interruption arrête la synthèse **entre deux phrases**. La phrase en cours de calcul est jetée, pas coupée au milieu.
- L'accueil d'Estelle met environ 9 s avant le premier son au premier appel, car le modèle se charge.
- La précision du STT sur votre accent n'est **pas mesurée** : il faut d'abord enregistrer vos 36 phrases (`docs/TESTS_REELS.md`, §4).
- Pocket TTS est installé sans ses dépendances : `pip check` signale `einops`, qui n'est pas utilisé par le modèle.
- La voix Estelle est sous licence CC BY 4.0 : il faut citer Kyutai et ne jamais la présenter comme une personne réelle.

## G. Git

- Branche `finalisation`. Commits : `ffdac59`, `228d7b5`, `5f3ec61`, `35e413f`, puis celui de ce rapport.
- Aucun push, aucune fusion, aucun dépôt distant configuré.
- Aucune donnée vocale ni aucun résultat sur voix réelle n'est versionné (`data/audio_eval/` est exclu de Git).
