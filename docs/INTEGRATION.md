# Intégration de l'interface premium

Branche `integration-premium`. L'application Gradio reste complète et utilisable ; `src/`, les modèles et la
configuration ne sont pas modifiés.

| Étape | Contenu | État |
|---|---|---|
| 1 | Interface validée enregistrée (`demo/assistant-vocal-premium.html`, référence du design) | fait |
| 2 | Découpage en modules (`app/web/`), moteur fictif retiré | fait |
| 3 | Serveur local et API (`app/server.py`, `app/api/`) | fait |
| 4 | Tour vocal côté serveur : contexte, ambiguïté, confirmation, réponses composées, nombres prononcés | fait, testé sur **fichiers audio** |
| 5 | Micro, silences, lecture, orbe et carte réels dans l'interface ; texte de confidentialité exact | fait ; appel complet réussi au microphone le 19/12/2026 |
| 6 | Interruption réelle, écho, faux déclenchements ; événement d'interruption au journal | à faire |
| 7 | Journal, Comparaison, Réglages, À propos | à faire |
| 8 | Vitesse et mémoire (10 tours, puis 3 appels de suite) | à faire |
| 9 | Vérification complète et documentation finale | à faire |

**Essayé au microphone : un seul appel complet (annulation), une seule voix.** Le reste des fonctions ne l'est pas encore.

## Lancer
`.venv\Scripts\python.exe app\server.py`, puis <http://127.0.0.1:7860>. Même port que Gradio : les deux applications ne
tournent pas ensemble. Le navigateur demande l'accès au micro au démarrage de l'appel ; un casque évite l'écho. Fermer les
onglets inutiles : viser 2 Go de RAM libre **avant** de lancer le serveur (il en prend environ 0,25 ; Whisper exige 1,5 Go
libres au moment de son chargement).

## Interface (`app/web/`)
| Fichier | Rôle |
|---|---|
| `js/engine.js` | Enchaîne écoute → serveur → voix → écoute ; erreurs et reprises |
| `js/sound.js`, `worklet/capture.js` | Micro, lecture de la voix, sons de l'interface |
| `js/vad.js` | Début et fin de parole d'après le volume ; WAV |
| `js/ui.js`, `js/orb.js`, `js/i18n.js` | Affichage, orbe, textes (français, anglais, arabe) |

- **Fin de phrase** : 0,9 s de silence, 1,4 s quand un numéro ou un nom est attendu. Le seuil suit le bruit de fond.
- **Le micro n'écoute pas pendant que l'assistante parle** (étape 6). Toucher l'orbe arrête la voix : la question est alors
  considérée comme non entendue et un « oui » la fait reposer. Une action déjà exécutée le reste.
- **Après une coupure, une demande n'est jamais envoyée deux fois** : l'état du serveur est lu d'abord.
- L'orbe suit le volume réel de la personne ou de l'assistante ; la carte vient du serveur (`app/api/card.py`).
- La conversation est en français ; la langue choisie ne change que l'interface.

## API
| Point d'accès | Rôle |
|---|---|
| `GET /api/status` | RAM libre, modèles (disponibles, chargés, RAM exigée), choix groupés, limites |
| `POST /api/sessions` `{stt?, nlu?, tts?, reply_mode?, voice?}` | Nouvel appel, message d'accueil (étapes) ; `voice` prépare le STT |
| `GET /api/sessions/{id}` | Dernier état connu, pour reprendre après une coupure |
| `PUT /api/sessions/{id}/models` | Change les modèles pour les tours suivants |
| `POST /api/sessions/{id}/text` `{text, heard?}` | Tour au clavier, tests et secours (étapes) |
| `POST /api/sessions/{id}/audio?heard=` | Tour vocal : corps brut WAV, FLAC, OGG ou MP3 (étapes) |
| `GET /api/sessions/{id}/audio/{n}` | Une phrase en WAV (2 dernières réponses) |
| `DELETE /api/sessions/{id}` | Raccrocher ; un tour en cours se termine d'abord |
| `POST /api/models/release` | Décharge tous les modèles |
| `GET /api/journal`, `GET /api/journal/{id}?details=` | Liste et détail des conversations |
| `POST /api/compare` `{text, models}` | Comparaison des modèles de compréhension |
| `GET /api/results` | Tableaux d'évaluation |

**Étapes** : réponse en flux, une ligne JSON par étape, dans l'ordre réel du traitement :
`session`, `stage` (`transcribing`, `understanding`, `speaking`, avec `loading` si le modèle doit être chargé),
`transcript`, `proposal`, `decision`, `reply`, `card` (carte « Demande en cours »), `audio` (une par phrase, dès qu'elle est prête), puis `done` (vue complète) ou `error` (`code` : `memory`, `audio`, `model`,
`internal`). Les erreurs connues avant le traitement utilisent un code HTTP et `{code, message}`.

## Assistante (`app/agent/`)
`evidence.py` (ce que la phrase contient) → `understanding.py` (contrôle du NLU et contexte) → politique de `src/` →
`composer.py` (réponse) → `speech.py` (texte prononçable) → `voice.py` (RAM, son reçu, phrases).
- **Le modèle propose, la phrase doit confirmer.** Le NLU scratch peut se tromper avec 100 % de confiance (« et pour les
  conditions d'annulation ? » → annulation). Une action exige donc les mots qui la demandent ; un numéro ou un nom absent de
  la phrase est écarté ; deux numéros, deux actions ou un doute donnent une question, jamais une action.
- **Un « oui » confirme la question posée, et elle seule** : il doit être explicite, sans réserve, et répondre à la dernière
  question. `heard=true` signifie que la question a été jouée en entier avant la réponse. Par défaut la voix est considérée
  comme **non** entendue : la question est reposée.
- Après une question annexe, l'action en attente est abandonnée, puis reproposée : il faut une nouvelle confirmation.
- **Réponses composées**, sans texte libre : chaque fait vient de la décision, de la commande en base ou de la FAQ. Une
  question sans réponse connue reçoit « Je n'ai pas cette information ».
- Qwen peut reformuler les réponses sans effet (`reply_mode=generative`) ; sa phrase est refusée si un nombre, un statut,
  une négation ou un nom diffère. Les demandes d'identité, confirmations et actions ne lui sont jamais confiées.
- MMS ignore les chiffres et le « w » sans avertir : tout est écrit en lettres avant la synthèse.
- Whisper et MMS restent ensemble seulement si la RAM libre couvre le second modèle **et** la marge du garde-fou
  (0,8 Go) ; sinon ils alternent. Après un tour vocal, Whisper est rechargé pendant que la réponse est jouée.
- Les phrases générales déjà synthétisées sont réutilisées en mémoire ; jamais celles qui contiennent un chiffre ou le nom.
- Silence, bruit, texte inventé ou répété par Whisper : le NLU n'est pas appelé, l'assistante demande de répéter.

### Essai réel de l'étape 4 (19/12/2026)
Whisper-base, NLU scratch et MMS réels sur ce PC, garde-fou actif, **fichiers audio synthétisés par MMS** : ni micro, ni
voix humaine. Annulation de la commande 1042 menée jusqu'à l'exécution : 6 tours vocaux, et **l'identité saisie au clavier**,
car Whisper-base n'a jamais restitué correctement le code postal de ces voix de synthèse (20250 → « 2250 »).
- Transcription : 1,5 à 3,2 s. Première phrase audible : 3,9 à 11 s après l'envoi ; accueil à froid : 19 s.
- « Oui » après une question annexe, puis « oui » avant la fin de la question : question reposée, aucune écriture.
- Si la RAM manque (moins de 1,5 Go libres pour Whisper), le tour échoue avec un message clair ; l'appel reste ouvert.

### Essais de l'étape 5 (19/12/2026)
- **Page complète avec de faux modèles et un son injecté à la place du micro** : accueil, capture, détection de fin de
  phrase, carte, masquage, annulation exécutée, micro coupé, micro refusé, clavier, interruption par l'orbe, raccrocher.
- **Vrais modèles, son injecté** : accueil dit par MMS dans la page, phrase captée et envoyée, puis Whisper refusé par le
  garde-fou (0,8 Go libres) : message clair, appel conservé. **Aucun appel complet avec les vrais modèles dans la page.**
- **Premier appel au vrai microphone, vrais modèles** : accueil, capture, Whisper, NLU et MMS ont fonctionné ensemble ;
  « Je voudrais annuler la commande 1042 » compris du premier coup. Identité **non** vérifiée : nom et code postal mal
  transcrits par whisper-base. Appel non terminé.
- **Corrections** (`NameHints`, `clean_transcript`) mesurées sur 32 phrases de synthèse Windows (3 voix ; 8 noms, dont
  5 clients), pas sur une voix humaine :

  | | avant | après |
  |---|---|---|
  | noms reconnus | 16/32 | 23/32 (clients : 18/20) |
  | codes postaux dits en un nombre | 3/24 | 9/24 |
  | pris pour un autre client | 0 | 0 |

  Le code postal est donc demandé chiffre par chiffre, et le clavier est proposé après un échec. La vérification
  d'identité (`src/`) n'a pas changé : trois informations exactes, trois essais.
- **Whisper-small compressé (`faster-whisper`, int8) essayé, non retenu** : 9 noms sur 9, mais codes postaux pas
  meilleurs (1/7), environ 2,1 Go réservés (RAM libre tombée à 0,5 Go) et 10 s par phrase ou plus. Avec la marge du
  garde-fou il faudrait 3 Go libres. Mesure interrompue pour ne pas faire travailler le disque.
- **Premier appel complet à la voix** (session `61072fd73177`, « Recommandé », corrections en place) : 8 tours, tous au
  microphone ; commande 1042, identité vérifiée, « Oui, je confirme », annulation exécutée, fin de l'appel. 2 min 59.
  Accueil : 36 s avant le premier son (chargement de MMS). Ensuite 3,6 à 7,4 s entre l'envoi de la phrase et la voix.
  Le code postal a demandé trois essais ; les causes relevées sont corrigées et rejouées par un test, pas encore au micro.
- Deux enregistrements précédents ont duré 20 et 28 s, au volume maximal : fin de phrase non détectée, cause non établie.
- **Reste à essayer** : autres demandes à la voix, écho des haut-parleurs, seuils de `vad.js` dans le bruit.

## Données conservées
| Donnée | Conservation |
|---|---|
| Voix de la personne | Fichier temporaire supprimé avant la transcription |
| Voix de l'assistante | En mémoire seulement, jusqu'à la fin de l'appel ; phrases générales jusqu'à l'arrêt du serveur |
| Transcription, proposition du modèle, demande retenue, décision, action, réponse, durées, erreurs | `logs/session_*.jsonl`, sur ce PC, sans effacement automatique |
| Commandes modifiées | Copie en mémoire, perdue à la fin de l'appel |

## Choix
- Les étapes viennent du journal de session (`ObservedLogger`) : aucune étape inventée. `src/` n'est pas modifié.
- Un seul fil d'exécution pour les modèles ; 4 demandes en attente au plus ; le garde-fou RAM du service s'applique tel quel.
- 8 appels au plus, fermés après 30 minutes d'inactivité.
- Serveur sur 127.0.0.1 seulement ; requêtes d'autres sites refusées (`Host`, `Origin`) ; scripts externes interdits (CSP).
- Nom du client et commande transmis seulement après vérification de l'identité par la politique.
