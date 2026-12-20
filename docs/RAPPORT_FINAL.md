# Rapport final – finalisation de l'assistante (19/12/2026, branche `finalisation`)

> **20/12/2026 : l'interface Premium d'origine a été restaurée** depuis `819da05`. Détail : [FRONTEND.md](FRONTEND.md).

## 1. Fonctionnalités corrigées
| Sujet | Avant | Maintenant |
|---|---|---|
| Interface | Gradio et Premium côte à côte | Premium seule (`app/server.py`, `app/web/`), design d'origine |
| Modèles STT | Trois choix, dont « Recommandé » | From Scratch (par défaut) et Whisper (référence) |
| Identité | Essai perdu sur une erreur de transcription | Relecture, « oui », puis comparaison ; seuls les échecs **confirmés** comptent (3 au plus) ; le champ faux n'est jamais indiqué |
| Conseillers | Phrase parfois prise pour une modification | Horaires donnés (lundi à samedi, 9 h à 19 h), aucun transfert annoncé ; l'assistante répond 24 h/24 |
| Silence | L'appel restait muet | Relance après 12 s, puis mise en pause du micro |
| Mot isolé pendant la relecture | « Oui, c'est exact » transcrit « ex » devenait le nom du client | Demande de répéter, informations gardées |
| Commandes | Perdues à la fin de l'appel | Conservées dans `data/orders/orders.sqlite` |
| Journaux | Sans limite de durée | Nom et code postal masqués ; fichiers de plus de 30 jours effacés au démarrage |

L'orbe est celui de l'interface Premium d'origine.

## 2. Fichiers modifiés
Liste exacte : `git diff --stat sauvegarde-avant-finalisation finalisation`.
- Dialogue : `app/agent/*`, `src/voice_secretary/dialogue/*`, `orders/store.py`, `opening_hours.py` (nouveau), `logging_utils.py`.
- STT : `stt/scratch_decoder.py` et `stt/scratch_guided.py` (nouveaux), `registry.py`. `ScratchSTT` et les poids d'origine sont intacts.
- Interface : `app/api/*`, `app/web/*`.
- Outils : `tools/journal.py`, `tools/reset_orders.py`, `evaluation/compare_nlu.py`, `evaluation/eval_stt_synthetique.py` (nouveaux).

## 3. Fichiers supprimés (tous récupérables dans l'historique Git)
| Fichier | Raison |
|---|---|
| `app/gradio_app.py`, `app/ui/*`, `tests/test_ui.py` | Interface Gradio et ses tests |
| `src/voice_secretary/pipeline.py`, `tools/smoke_voice_pipeline.py` | Chaîne utilisée seulement par Gradio |
| `demo/assistant-vocal.html` | Première maquette simulée, remplacée par l'application réelle |

Déplacés : `record_eval.py` et `chat_cli.py` vers `tools/` ; `test_pipeline_service.py` est devenu `test_service.py`.

## 4. Fonctionnalités conservées
Suivi, confirmation, annulation, changement de créneau, d'adresse et de quantité, questions fréquentes, interruption,
confirmation explicite avant toute écriture, garde-fou RAM (marge de 0,8 Go inchangée), entraînement, évaluation,
checkpoints, jeux de données. Qwen reste un outil d'évaluation, jamais un choix client.

## 5. Tests
- Python : **2 705 réussis, 0 échec, 218 non lancés** (entraînement sur CPU, sur demande). Navigateur : **26 réussis, 0 échec**.
- Application réelle, texte tapé : identité, confirmation, demande de conseiller, abandon, fin d'appel ; ordinateur,
  mobile, thèmes clair et sombre, français et arabe (interface restaurée).
- Application réelle, **voix de synthèse envoyées à l'API**, sans micro ni page, quatre phrases par appel :

| Voix | From Scratch | Whisper |
|---|---|---|
| Julie | Numéro et nom justes, code postal faux (10250 au lieu de 20250) | Numéro et code postal faux |
| Paul | Nom juste, numéro et code postal faux | Numéro et code postal faux |

Dans ces appels, « Oui, c'est exact » n'a pas été compris par From Scratch pour les deux voix, mais l'a été par Whisper ;
la demande de conseiller a abouti partout. **Aucune identité n'a été vérifiée par la voix** et aucune commande modifiée.

## 6. Résultats From Scratch
Mesure sur 108 sons par condition : 36 phrases dites par 3 voix de synthèse Windows, réglages figés avant la mesure.
Mêmes sons et même normalisation pour les trois colonnes.

| Au calme | Scratch avant | Scratch après | Whisper-base |
|---|---|---|---|
| WER / CER | 0,557 / 0,258 | **0,267 / 0,201** | 0,242 / 0,123 |
| Transcriptions vides | 2 | 18 | 0 |
| Numéro exact (faux) sur 21 | 0 (5) | 12 (5) | 7 (6) |
| Code postal exact (faux) sur 27 | 1 (9) | 20 (2) | 16 (11) |
| Nom exact (faux) sur 30 | 0 (19) | 12 (7) | 4 (17) |

| Bruit à 12 dB | Scratch avant | Scratch après | Whisper-base |
|---|---|---|---|
| WER / CER | 0,890 / 0,579 | 0,765 / 0,704 | **0,365 / 0,188** |
| Transcriptions vides | 4 | 63 | 1 |
| Numéro / code postal / nom exacts | 0 / 0 / 0 | 0 / 0 / 0 | 4 / 14 / 2 |

| Coût sur ce PC | Scratch avant | Scratch après | Whisper-base |
|---|---|---|---|
| Latence médiane / p95 (s) | 0,025 / 0,038 | 0,061 / 0,312 | 1,378 / 1,945 |
| Mémoire (Go) / chargement (s) | 0,39 / 2,9 | 0,21 / 1,9 | 0,75 / 32 |

## 7. Comparaison avec Whisper
- **Au calme**, les WER sont proches (0,267 contre 0,242). Whisper garde un meilleur CER ; From Scratch lit mieux les numéros,
  les codes postaux et les noms, et répond environ vingt fois plus vite.
- **Dans le bruit**, Whisper est nettement meilleur. From Scratch refuse le plus souvent et l'assistante fait répéter.
- Le gain vient du **décodage** (modèle de langue en caractères, forme attendue de la réponse, seuil de confiance), pas d'un
  nouvel entraînement.
- **Biais à signaler** : ce décodage connaît les phrases et les noms de la boutique, ce qui avantage From Scratch. Le nom
  attendu pour la commande en cours ne lui est jamais transmis. Whisper reçoit seulement des indices de noms.
- Sur la validation MLS + FLEURS, mesurée sur Colab **avant** ce travail : WER 62,1 %, CER 26,9 %. C'est la seule mesure sur
  des voix humaines ; elle ne décrit pas le nouveau décodage.

## 8. Problèmes restants
1. **Deux appels au vrai microphone (20/12/2026)**, une seule personne : Whisper a permis un appel complet à la voix, identité
   vérifiée. From Scratch n'a pas compris les réponses de 13 à 18 s ; l'appel a été fini au clavier. Les corrections
   ci-dessous n'ont **pas encore été essayées au micro**.
2. Aucune mesure sur voix humaine pour le décodage amélioré.
3. From Scratch reste faible dans le bruit, et certaines voix lui font lire un mauvais numéro : la relecture protège la
   commande, mais l'appel s'allonge. Le clavier reste le secours.
4. Le test final MLS/FLEURS n'a pas été ouvert : il ne peut servir qu'une fois, après validation définitive.
5. Écho des haut-parleurs et seuils de détection de parole : à vérifier au micro. Un casque est conseillé.
6. TTS : MMS seulement ; la version From Scratch n'est pas commencée.

## 9. Lancer l'application
Fermer les applications lourdes (viser 2 Go de RAM libre), puis :

```powershell
& "C:\Users\pc\Documents\Voice Agent\.venv\Scripts\python.exe" -X utf8 "C:\Users\pc\Documents\VoiceAgent-frontend\app\server.py"
```

Ouvrir <http://127.0.0.1:7860>, autoriser le micro, choisir From Scratch ou Whisper en haut à gauche.
Identité de démonstration : commande 1042, Sara Benali, code postal 20250. Arrêter avec Ctrl+C.

Remettre les commandes fictives à zéro, application fermée (l'ancienne base est copiée) :

```powershell
& "C:\Users\pc\Documents\Voice Agent\.venv\Scripts\python.exe" -X utf8 "C:\Users\pc\Documents\VoiceAgent-frontend\tools\reset_orders.py" --oui
```

## Corrections après les appels réels du 20/12/2026

| Défaut constaté | Cause | Correction |
|---|---|---|
| From Scratch rend un texte vide ou faux sur une longue réponse | 13 à 18 s lues d'un bloc ; « mon numéro de commande est… » absent des formes connues | Découpage aux pauses pour les réponses d'identité, formes ajoutées |
| « Elle Heur » pris pour un nom | Lecture libre, non reconnue par la grammaire | Nom incertain redemandé, jamais noté |
| « des informations sur ma commande » → « Souhaitez-vous confirmer ? » | Erreur du NLU | Traité comme une demande de suivi |
| « Non, non, c'est Sara, Benali » ignoré | Virgule au milieu du nom | Nom reconnu |
| « deux cent… » → changement de quantité | Début d'un nombre pris pour une quantité | Écarté |
| « Oui » à la question sur l'article → demande perdue | Demande oubliée à la vérification d'identité | Demande gardée ; l'action reste à confirmer |
| Nom donné → « je n'arrive pas à noter votre code postal » | Essai compté à tort | Plus compté comme un échec |

Longues réponses avec pauses, 18 sons de **synthèse** (3 voix, bruit à 30 et 18 dB), mêmes poids. Ces sons ont servi à la mise
au point : ce n'est pas une évaluation indépendante.

| From Scratch | Avant | Après |
|---|---|---|
| Numéro de commande exact | 14/18 | 16/18 |
| Code postal exact | 6/18 | 9/18 |
| Nom exact | 0/12 | 8/12 |

Le code postal reste faux 5 fois sur 18 (« vingt mille » lu « dix mille ») : la relecture avant vérification reste indispensable.
Jeu d'évaluation habituel (phrases courtes) : WER au calme 0,275 contre 0,267 avant ; avec bruit 0,737 contre 0,765.
Aucun réentraînement, poids inchangés.
