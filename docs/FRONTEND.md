# Interface Premium (`app/web/`)

Interface d'origine, restaurée le 20/12/2026 depuis le commit `819da05`. **Aucun changement visuel sans accord** :
`tests/test_web.py` compare les styles, le balisage et l'orbe à la référence `demo/assistant-vocal-premium.html`.

| Fichier | État par rapport à `819da05` |
|---|---|
| `index.html`, `styles.css`, `js/orb.js`, `js/main.js`, `js/vad.js`, `worklet/capture.js` | Identiques |
| `js/ui.js` | Menu à deux choix (From Scratch par défaut, Whisper), lien avec le serveur actuel, masquage du code postal |
| `js/i18n.js` | Noms des deux modèles, texte de confidentialité exact |
| `js/sound.js`, `js/engine.js` | Relance après 12 s de silence, choix du modèle, code postal relu écrit « 20250 » ; aucun effet sur le design |

**Code postal** : affiché en entier seulement pendant la relecture, pour que la personne puisse le contrôler. Il devient
« 20••• », à l'écran et dans la transcription copiée, dès que l'identité est vérifiée ou bloquée, ou que l'appel se termine.
Le serveur garde la valeur complète pour la vérification.

**Carte « Demande en cours »** : chaque champ a sa ligne orange, seulement quand sa valeur change. Elle part du mot qui donne la
valeur, sinon du dernier mot de la phrase. Le nom dicté s'affiche « à confirmer » jusqu'à la vérification d'identité ; le
statut et la livraison n'apparaissent qu'après.

La police Inter est chargée depuis Google Fonts, comme à l'origine ; hors ligne, Segoe UI prend le relais.

La version simplifiée, retirée, reste consultable : étiquette Git `interface-simplifiee`.
