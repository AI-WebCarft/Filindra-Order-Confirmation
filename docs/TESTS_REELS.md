# Tests réels au micro – à faire par l'équipe

Les tests automatiques (`pytest`, `node --test`) prouvent la logique : décisions, écritures, annulation de la voix
côté serveur, porte anti-écho côté navigateur. Ils **ne prouvent pas** que le micro, la transcription réelle ou la voix
fonctionnent dans une vraie pièce. Les points ci-dessous se vérifient à la main, avec le vrai micro, dans l'interface
premium, et chaque ligne se note **réussi / échoué / non testé**. Une fonctionnalité vocale n'est déclarée validée
qu'après ce test.

## Préparation

```powershell
cd C:\Users\pc\Documents\VoiceAgent-frontend
```

```powershell
& "C:\Users\pc\Documents\Voice Agent\.venv\Scripts\python.exe" tools\reset_orders.py --oui
```

```powershell
& "C:\Users\pc\Documents\Voice Agent\.venv\Scripts\python.exe" -X utf8 app\server.py
```

Ouvrir <http://127.0.0.1:7860> dans Chrome ou Edge, autoriser le micro. Fermer les autres applications lourdes
(viser 2,5 Go de RAM libre : Estelle 1,0 Go + STT + marge du garde-fou). Noter : micro intégré ou casque, haut-parleurs
ou écouteurs, bruit de la pièce.

## 1. Voix Estelle et accueil de Filindra

| # | Action | Attendu |
|---|---|---|
| 1.1 | Démarrer un appel parlé | L'accueil de Filindra est **entendu** avec la voix Estelle (claire, proche) ; le texte affiché est exactement celui qui est prononcé |
| 1.2 | Répondre « Oui » | Filindra demande la vérification d'identité, rien n'est confirmé |
| 1.3 | Nouvel appel, répondre « Non, c'est son mari » | Aucune information sur la commande ; demande de passer le téléphone |
| 1.4 | Nouvel appel, « Elle n'est pas là » | Pas de promesse de rappel ; horaires des conseillers donnés |
| 1.5 | Nouvel appel, ne rien dire | Relances limitées, puis fin propre |

Fichier de contrôle : `tools\journal.py <session>` montre `tts_result` avec `model: pocket-tts-estelle`.

## 2. Barge-in (interruption par la voix)

| # | Action | Attendu |
|---|---|---|
| 2.1 | Pendant une longue réponse, parler franchement (« Attendez, je veux annuler ») | La voix s'arrête en moins d'une seconde ; la réponse est marquée interrompue ; votre phrase est transcrite |
| 2.2 | Pendant une réponse, tousser ou dire « hm » | La voix continue ; rien n'est envoyé |
| 2.3 | Haut-parleurs du PC à volume normal, sans parler | La voix de Filindra ne s'interrompt **jamais** elle-même (écho) |
| 2.4 | Interrompre une question « Confirmez-vous … ? » par « oui » | La question est **reposée** : un oui qui coupe la question ne confirme rien |
| 2.5 | Même test avec un casque | Interruption plus sensible, aucune auto-interruption |

Contrôle : dans le journal, `tts_result` porte `interrupted: true` et moins de phrases que la réponse complète.
Si 2.3 échoue (auto-interruption), noter le matériel : la porte anti-écho apprend le rapport micro / haut-parleurs
pendant la lecture, et l'annulation d'écho du navigateur dépend du matériel.

## 3. Parcours métier au micro

| # | Phrase(s) | Attendu |
|---|---|---|
| 3.1 | « Je voudrais annuler ma commande » → 1042, Sara Benali, 20250 → « oui » → « oui » | Annulation exécutée une seule fois |
| 3.2 | Même demande une seconde fois | Refus « déjà annulée » |
| 3.3 | Nom mal entendu → « non, le nom c'est Sara Benali » | Relecture corrigée ; l'annulation reste la demande |
| 3.4 | « Annuler » puis « finalement je préfère changer le créneau » | Changement suivi ; un mot isolé (« modifier ») fait demander confirmation |
| 3.5 | Dicter le numéro chiffre par chiffre avec des pauses | Le numéro n'est pas coupé (patience 1,4 s pour les nombres) |
| 3.6 | Confirmer la commande 1045 (Mathis Mercier, 13001) | Refus « déjà confirmée » |

## 4. Votre accent : banc STT sur votre propre voix

Enregistrement local des 36 phrases du banc (numéros, codes postaux, noms, négations). Les WAV restent sur le PC
(`data/audio_eval/`, exclu de Git) ; consentement : `docs/consentement_enregistrement.md`.

```powershell
& "C:\Users\pc\Documents\Voice Agent\.venv\Scripts\python.exe" tools\record_eval.py --jeu stt
```

Ouvrir <http://127.0.0.1:7861>, code locuteur `L01`, lire chaque phrase comme au téléphone. Puis, **un modèle par
commande** (8 Go de RAM) :

```powershell
& "C:\Users\pc\Documents\Voice Agent\.venv\Scripts\python.exe" -X utf8 evaluation\eval_stt_synthetique.py --voix-reelle L01 --modeles apres
```

```powershell
& "C:\Users\pc\Documents\Voice Agent\.venv\Scripts\python.exe" -X utf8 evaluation\eval_stt_synthetique.py --voix-reelle L01 --modeles whisper
```

Résultats : `data/audio_eval/resultats/stt_L01_*.json` (WER, CER, identité exacte / fausse, négations gardées,
latence, RAM). Le chiffre qui compte le plus pour la sécurité est **`*_faux`** (une identité lue fausse), pas le WER :
une transcription vide fait répéter, une transcription fausse peut tromper la relecture.

## 5. Pannes

| # | Action | Attendu |
|---|---|---|
| 5.1 | Arrêter le serveur pendant un appel | Message clair dans l'interface ; aucune réponse inventée |
| 5.2 | Ouvrir une application lourde (RAM < 2 Go) puis parler | Message du garde-fou mémoire ; état de la commande inchangé |
| 5.3 | Nouvel appel après un appel interrompu | Aucun reste du contexte précédent |
