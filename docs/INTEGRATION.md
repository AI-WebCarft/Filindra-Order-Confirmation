# Intégration de l'interface premium

Branche `integration-premium`. L'application Gradio reste complète et utilisable ; `src/`, les modèles et la
configuration ne sont pas modifiés.

| Étape | Contenu | État |
|---|---|---|
| 1 | Interface validée enregistrée (`demo/assistant-vocal-premium.html`, référence du design) | fait |
| 2 | Découpage en modules (`app/web/`), moteur fictif retiré | fait |
| 3 | Serveur local et API (`app/server.py`, `app/api/`) | fait |
| 4 | Conversation texte dans l'interface (vrai NLU, vraie politique, vraies commandes) | à faire |
| 5 | Journal, Comparaison, Réglages, À propos | à faire |
| 6–8 | MMS, Whisper, STT scratch, Qwen, micro réel (un modèle à la fois, RAM mesurée) | à faire |
| 9 | Vérification complète et documentation finale | à faire |

## Lancer
`.venv\Scripts\python.exe app\server.py`, puis <http://127.0.0.1:7860>. Même port que Gradio : les deux applications ne
tournent pas ensemble. **Jusqu'à l'étape 4, la page affiche « Connexion perdue » au démarrage d'un appel** : utiliser
Gradio pour les démonstrations.

## API
| Point d'accès | Rôle |
|---|---|
| `GET /api/status` | RAM libre, modèles (disponibles, chargés, RAM exigée), choix groupés, limites |
| `POST /api/sessions` `{stt?, nlu?, tts?, reply_mode?}` | Nouvel appel, message d'accueil (étapes) |
| `GET /api/sessions/{id}` | Dernier état connu, pour reprendre après une coupure |
| `PUT /api/sessions/{id}/models` | Change les modèles pour les tours suivants |
| `POST /api/sessions/{id}/text` `{text}` | Tour au clavier (étapes) |
| `POST /api/sessions/{id}/audio` | Tour vocal : corps brut WAV, FLAC, OGG ou MP3 (étapes) |
| `GET /api/sessions/{id}/audio/{n}` | Réponse vocale en WAV (les 2 dernières) |
| `DELETE /api/sessions/{id}` | Raccrocher ; un tour en cours se termine d'abord |
| `POST /api/models/release` | Décharge tous les modèles |
| `GET /api/journal`, `GET /api/journal/{id}?details=` | Liste et détail des conversations |
| `POST /api/compare` `{text, models}` | Comparaison des modèles de compréhension |
| `GET /api/results` | Tableaux d'évaluation |

**Étapes** : réponse en flux, une ligne JSON par étape, dans l'ordre réel du traitement :
`session`, `stage` (`transcribing`, `understanding`, `speaking`, avec `loading` si le modèle doit être chargé),
`transcript`, `proposal`, `decision`, `reply`, puis `done` (vue complète) ou `error` (`code` : `memory`, `audio`, `model`,
`internal`). Les erreurs connues avant le traitement utilisent un code HTTP et `{code, message}`.

## Choix
- Les étapes viennent du journal de session (`ObservedLogger`) : rien n'est ajouté au service, rien n'est inventé.
- Un seul fil d'exécution pour les modèles ; 4 demandes en attente au plus ; le garde-fou RAM du service s'applique tel quel.
- 8 appels au plus, fermés après 30 minutes d'inactivité.
- L'enregistrement vocal passe par un fichier temporaire supprimé aussitôt. Le **texte** de la conversation, lui, est
  écrit dans `logs/`, comme avec Gradio.
- Serveur sur 127.0.0.1 seulement ; requêtes d'autres sites refusées (`Host`, `Origin`) ; scripts externes interdits (CSP).
- Nom du client et commande transmis seulement après vérification de l'identité par la politique.
