# Rapport final – finalisation de l'assistante (19/12/2026, branche `finalisation`)

## 1. Fonctionnalités corrigées
| Sujet | Avant | Maintenant |
|---|---|---|
| Interface | Gradio et Premium côte à côte | Premium seule (`app/server.py`, `app/web/`), simplifiée |
| Modèles STT | Trois choix, dont « Recommandé » | From Scratch (par défaut) et Whisper (référence) |
| Identité | Essai perdu sur une erreur de transcription | Relecture, « oui », puis comparaison ; seuls les échecs **confirmés** comptent (3 au plus) ; le champ faux n'est jamais indiqué |
| Conseillers | Phrase parfois prise pour une modification | Horaires donnés (lundi à samedi, 9 h à 19 h), aucun transfert annoncé ; l'assistante répond 24 h/24 |
| Silence | L'appel restait muet | Relance après 12 s, puis aide au clavier ou pause |
| Mot isolé pendant la relecture | « Oui, c'est exact » transcrit « ex » devenait le nom du client | Demande de répéter, informations gardées |
| Commandes | Perdues à la fin de l'appel | Conservées dans `data/orders/orders.sqlite` |
| Journaux | Sans limite de durée | Données personnelles masquées ; fichiers de plus de 30 jours effacés au démarrage |
| Orbe | Ancienne version | Sphère fluide jaune et orange, quatre états et interruption, repli Canvas 2D, mouvement réduit |

Le code de référence de l'orbe annoncé « séparément » **n'a pas été reçu** : l'orbe est construit d'après sa description.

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
| `demo/assistant-vocal.html`, `demo/assistant-vocal-premium.html` | Maquettes simulées, remplacées par l'application réelle |

Déplacés : `record_eval.py` et `chat_cli.py` vers `tools/` ; `test_pipeline_service.py` est devenu `test_service.py`.

## 4. Fonctionnalités conservées
Suivi, confirmation, annulation, changement de créneau, d'adresse et de quantité, questions fréquentes, interruption,
confirmation explicite avant toute écriture, garde-fou RAM (marge de 0,8 Go inchangée), entraînement, évaluation,
checkpoints, jeux de données. Qwen reste un outil d'évaluation, jamais un choix client.

## 5. Tests
- Python : **2 678 réussis, 0 échec, 218 non lancés** (entraînement sur CPU, sur demande). Navigateur : **24 réussis, 0 échec**.
- Application réelle, texte tapé : identité, confirmation, demande de conseiller, abandon, fin d'appel ; ordinateur,
  mobile, thèmes clair et sombre, repli 2D.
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
1. **Le nouveau parcours n'a pas été essayé au vrai microphone**, dans aucune des deux configurations (le navigateur de test
   bloque le micro). Le seul appel complet au micro date de la version précédente, avec l'ancien choix « Recommandé ».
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

Ouvrir <http://127.0.0.1:7860>, autoriser le micro, choisir From Scratch ou Whisper en haut à droite.
Identité de démonstration : commande 1042, Sara Benali, code postal 20250. Arrêter avec Ctrl+C.

Remettre les commandes fictives à zéro, application fermée (l'ancienne base est copiée) :

```powershell
& "C:\Users\pc\Documents\Voice Agent\.venv\Scripts\python.exe" -X utf8 "C:\Users\pc\Documents\VoiceAgent-frontend\tools\reset_orders.py" --oui
```
