# Refonte du frontend (branche `frontend-refonte`)

Références : capture d'écran fournie (mise en page « appel avec un agent IA ») et palette / orbe de
*Ai Agent Animation* (Lalit, Dribbble). L'orbe est **recréé en CSS** : aucun fichier de l'auteur n'est utilisé.

## Ce qui a changé (frontend uniquement)
| Fichier | Rôle |
|---|---|
| `app/gradio_app.py` | Nouvelle mise en page : carte « Demande en cours » à gauche, panneau d'appel à droite (pastilles, orbe, transcription, saisie). Réglages et détails techniques dans des volets repliables. Mêmes fonctions et mêmes entrées des points d'accès ; deux sorties HTML ajoutées (carte, transcription) |
| `app/ui/render.py` | Vue du service → HTML (carte, transcription), texte échappé, aucune donnée inventée (barre grise tant qu'une information est inconnue) |
| `app/ui/theme.css` | Palette, cartes, pastilles, transcription, orbe (boucle de 15 s et états), petits écrans, `prefers-reduced-motion` |
| `app/ui/call.js` | États de l'orbe, minuteur d'appel, pause quand la page est cachée ; aucun appel réseau |
| `tests/test_ui.py` | Rendu, échappement, états, contraintes de performance du CSS, onglets et points d'accès inchangés |

Non modifiés : `src/` (service, modèles, politique de sécurité), configuration, données, notebooks.

## Orbe
- **Attente** : recréation de la boucle de 15 s de la référence (disque orange, phase « lune » crème, retour à
  l'orange avec reflets), 5 couches dont seules la rotation et l'opacité sont animées.
- **Écoute** (enregistrement au micro) : orbe légèrement agrandi et éclairci.
- **Traitement** (requête en cours) : léger balayage lumineux.
- **Parole** (lecture de la réponse vocale) : respiration douce.
- **Erreur** (message d'erreur de l'application) : anneau rouge et bref tremblement, retour à l'attente après 5 s.
- Les états sont déduits des événements déjà présents dans l'interface ; la logique du micro, du STT, du NLU et
  du TTS n'est pas modifiée.
