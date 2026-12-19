# Interface (`app/web/`)

Une seule page, servie par `app/server.py`, sans police, script ni image venus d'Internet (CSP stricte).

| Élément | Comportement |
|---|---|
| Accueil | Nom, message de bienvenue, orbe, « Démarrer la conversation » |
| Modèle | From Scratch (par défaut) ou Whisper |
| Disponibilité | Assistante 24 h/24 ; conseillers du lundi au samedi, 9 h à 19 h, état du moment donné par le serveur |
| Appel | Transcription, informations de la commande après vérification, champ clavier toujours visible, fin d'appel |
| Silence | Relance après 12 s, puis aide au clavier ou pause |
| Affichage | Thème clair par défaut, thème sombre, mobile, français, anglais, arabe |

## Orbe (`js/orb.js`)
Sphère jaune et orange dessinée en WebGL, d'après une description écrite : aucun code ni fichier extérieur.
États : attente, écoute, réflexion, parole, interruption. L'écoute suit le volume du micro, la parole celui de la voix jouée.
Sans WebGL, un dessin Canvas 2D prend le relais (essai : `?orbe=2d`). Le mouvement est réduit si Windows le demande.
