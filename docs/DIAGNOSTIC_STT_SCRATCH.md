# Diagnostic du STT From Scratch – pourquoi il échoue sur vos enregistrements réels

Audit en lecture seule du 21/12/2026 (les corrections qui en découlent sont décrites à la fin). Aucun fichier du projet, checkpoint, jeu de données ou enregistrement n'a été
modifié. Les expériences ont été faites en mémoire, avec des scripts placés dans le dossier temporaire de la session.

Sources :
- `notebooks/03_stt_data_prep.ipynb` et `04_stt_scratch_train.ipynb` ;
- `src/voice_secretary/stt/*`, `training/stt_train.py`, `data_prep/stt_data.py` ;
- `models/stt_scratch/config.json` ;
- les manifests `data/manifests/` ;
- les fichiers Colab `best.pt.json`, `fin.json`, `plan.json` et `journal_entrainement.jsonl`, relus dans l'historique des sessions du 18/12 ;
- les 36 enregistrements de L01.

## 1. Constat central : le modèle est faible sur ses propres données de validation

`models/stt_scratch/config.json` (identique à `best.pt.json` sur Drive) :

| Validation | WER | CER |
|---|---|---|
| Moyenne | **0,621** | 0,269 |
| MLS dev | 0,528 | — |
| FLEURS validation | **0,714** | — |

Sur vos enregistrements, l'application obtient un WER de 0,59 à 0,63. **Le modèle ne s'effondre pas sur votre voix : il
était déjà à ce niveau sur ses propres données de validation**, lues par des locuteurs qu'il n'a jamais entendus.

Le vrai écart se voit au niveau acoustique, en décodage glouton (le meilleur caractère trame par trame, sans aide) :
- CER 0,27 en validation ;
- **CER 0,485 sur vos enregistrements** (WER 0,885).

Le changement de conditions (livres audio lus contre phrases courtes au micro d'un PC portable) ajoute donc environ
20 points de CER à un modèle qui était déjà faible.

## 2. Ce qui est correct (vérifié, à écarter comme cause)

| Point | Preuve | Verdict |
|---|---|---|
| Checkpoint chargé = le meilleur | `config.json` et `best.pt.json` : même `sha256` `ae4d6c84…`, pas 50 000 ; `fin.json` : WER final 0,6222 au pas 50 899, contre 0,6212 pour le meilleur | Correct |
| Entraînement allé au bout | `fin.json` : `raison: termine`, 34 époques, 9,07 h de T4 (plafond 10 h), 1 466 pas par époque | Correct |
| Même traitement du son à l'entraînement et à l'inférence | Le log-Mel est **dans** le modèle (`scratch_model.LogMel`, 80 mels, fenêtre de 25 ms, pas de 10 ms) ; rééchantillonnage librosa à 16 kHz des deux côtés (`stt_train.py` l. 487-495, `audio.resample`) | Identique |
| Alphabet et cibles | `text_to_targets` / `normalize_for_wer` (chiffres écrits en lettres) ; 46 caractères plus le blanc, alphabet vérifié au chargement (`load_checkpoint`) | Correct |
| Décodage CTC | `greedy_decode` fusionne les répétitions puis retire les blancs ; 73 % de trames « blanc », normal pour du CTC | Correct |
| Niveau et normalisation | Normalisation par phrase : couper les silences ou normaliser sur la seule parole ne change presque rien (WER glouton entre 0,855 et 0,90, contre 0,885) | Pas une cause |
| Débruitage et marges ajoutés par l'application | Glouton 0,880 avec, contre 0,885 sans ; dans l'application, les retirer **dégrade** le résultat (16 phrases rejetées au lieu de 11) | Utiles |
| Débit de parole | Ralentir de 0,85 (WER 0,965) ou accélérer de 1,15 (0,980) dégrade le résultat | Votre débit n'est pas en cause |
| Décodage de l'application | Lecture libre avec modèle de langue du domaine : **WER 0,59** contre 0,885 en glouton | L'intégration **améliore** le modèle de 30 points |

**Les erreurs ne viennent pas de l'intégration dans l'application.** Elles viennent du modèle acoustique, donc des
données et de l'entraînement.

## 3. Causes racines, avec preuves

### C1 – Trop peu de données pour un modèle appris de zéro (cause n° 1)

- **Où** : notebook 03 et `notebooks/04` cellule 5 (`train_rows = clean_train(load_mls_train(...) + fleurs("train"))`),
  `data/manifests/mls_plan_b/RESUME.md`.
- **Preuve** :
  - 48,2 h de MLS (142 locuteurs, plafond de 45 min par locuteur) plus 10,3 h de FLEURS, soit **58,5 h au total** ;
  - un réseau CTC sur caractères de 7,4 M de paramètres, sans aucun pré-entraînement ;
  - la validation s'est stabilisée (0,6212 au pas 50 000, 0,6222 au pas 50 899) alors que le taux d'apprentissage avait
    fini de décroître : le modèle a appris ce que ces 58 h permettaient.
- **Impact** : WER de 0,62 même dans le domaine d'entraînement. C'est le plafond actuel.
- **Correction** : plus d'heures, et des voix plus variées.
- **Réentraînement : oui.**

### C2 – Les données ne ressemblent pas à un appel (cause n° 2)

- **Où** : `segments_selectionnes.csv`, `fleurs_fr_fr.csv`, `stt_data.clean_train` (`MAX_TRAIN_S`).
- **Preuve** :
  - **Durée** : 100 % des segments MLS durent au moins 10 s (médiane 14,9 s), contre 11,2 s pour FLEURS (12 segments
    sous 5 s, **aucun sous 3 s**). Vos réponses durent de 1,3 à 3 s.
  - **Style** : MLS contient des romans lus du XIXe siècle (« le pêcheur … pièces d'or … sultan »), FLEURS des phrases
    de Wikipédia lues.
  - **Vocabulaire du domaine** dans les transcriptions MLS : annuler **0**, postal **0**, livraison **0**, zéro **4**,
    code **2**, commande **6** ; aucun nom de client (Bennani, Kaddouri : 0).
- **Impact** :
  - par type de phrase, en glouton : CER 0,35 sur les phrases courantes, **0,58 sur les nombres, 0,57 sur les noms** ;
  - « un zéro cinq huit » est décodé « u », « nadia bennani » devient « naané » ;
  - le modèle de langue du domaine corrige ensuite une partie des erreurs, mais le son de départ est trop pauvre.
- **Correction** : ajouter des phrases courtes, parlées par des locuteurs variés (Common Voice français, CC0), et des
  phrases du domaine (chiffres, codes postaux, noms).
- **Réentraînement : oui.**

### C3 – Aucune variation de conditions d'enregistrement pendant l'entraînement

- **Où** : `scratch_model.spec_augment` (seule augmentation) et `TrainConfig.augment` dans `stt_train.py` l. 52.
- **Preuve** :
  - pas de variation de vitesse, de bruit, de réverbération, de micro ou de compression, ni de silence variable autour
    de la parole ;
  - en validation, MLS (même source que l'entraînement) donne 0,53 et FLEURS (autre source) 0,71 : 18 points perdus en
    changeant seulement de corpus ;
  - sur votre micro, le CER passe de 0,27 à 0,485.
- **Impact** : mauvaise généralisation à tout ce qui n'est pas un livre audio propre.
- **Correction** : variation de vitesse (0,9 / 1,0 / 1,1), bruit de fond, réverbération, gain, simulation de la
  bande et de la compression du micro, silences aléatoires de 0 à 0,6 s en début et en fin de phrase, comme le VAD.
- **Réentraînement : oui.**

### C4 – Impossible de dire s'il y a sous-apprentissage ou sur-apprentissage : rien ne l'enregistre

- **Où** : `stt_train.py`, `Trainer.fit` (l. 385-387) et `_eval_and_keep_best` (l. 414-425).
- **Preuve** :
  - la perte d'entraînement n'est qu'**affichée** tous les 50 pas, jamais écrite dans `journal_entrainement.jsonl` ;
  - aucun WER n'est mesuré sur les données d'entraînement ;
  - le journal (26 évaluations) n'existe que sur Drive : aucune copie dans le dépôt.
- **Ce qu'on peut affirmer** :
  - il n'y a **pas de sur-apprentissage visible** sur la validation : pas de remontée en fin d'entraînement ;
  - l'écart entre MLS et FLEURS montre un problème de **généralisation entre corpus**, cohérent avec la faible quantité
    de données et la faible variété ;
  - sous-apprentissage ou sur-apprentissage au sens strict : **non démontrable** avec ce qui a été enregistré.
- **Correction** : écrire dans le journal la perte d'entraînement et le WER sur un sous-ensemble fixe de
  l'entraînement à chaque évaluation, et rapatrier le journal dans le dépôt.
- **Réentraînement : non**, c'est une correction du code à faire avant le prochain.

### C5 – Pas de validation qui ressemble à un appel

- **Où** : `stt_data.validation_sets` (MLS dev plus FLEURS validation seulement).
- **Preuve** : le meilleur checkpoint est choisi sur des phrases longues et lues, sans aucun numéro ni nom.
- **Impact** : le critère de choix ne mesure pas l'usage réel.
- **Correction** : ajouter un jeu de validation court, du domaine : phrases synthétiques du domaine prononcées par
  plusieurs voix, et/ou un jeu d'équipe enregistré avec consentement, mais **réservé à la validation**, conformément à
  `tools/record_eval.py`.
- **Réentraînement** : nécessaire pour en profiter.

### C6 – Capacité réduite par rapport à la spécification

- **Où** : la docstring de `scratch_model.py` (« 7,4 M paramètres, écart documenté aux 10–20 M du §2.6 ») et
  `STTConfig` (`conv_channels=32`, 2 couches de convolution).
- **Preuve** : l'entrée convolutive est petite : 32 canaux, 2 couches.
- **Impact** : secondaire tant que les données manquent ; plus de capacité sans plus de données risquerait le
  sur-apprentissage.
- **Correction** : seulement avec plus de données (C1, C2), par exemple 3 couches de convolution à 64 canaux, pour
  revenir dans la fourchette de 10 à 20 M de paramètres prévue.
- **Réentraînement : oui.**

## 4. Verdict

1. **Le modèle actuel est-il correctement entraîné ?**
   - Techniquement, oui : la chaîne est correcte, le meilleur checkpoint est chargé, le traitement est identique entre
     entraînement et inférence, le décodage est correct, et l'entraînement est allé au bout.
   - Mais il est entraîné sur **trop peu de données, et pas les bonnes** pour un agent téléphonique : 58,5 h de lecture
     longue, aucune phrase courte, aucun vocabulaire du domaine, aucune variation de conditions.
2. **Les notebooks sont-ils prêts ?** Ils sont fiables (reprise, budget, M0, absence de fuite entre jeux), mais il faut
   les corriger **avant** un nouvel entraînement : les données (C2), l'augmentation (C3), le journal (C4), la validation
   du domaine (C5) et un démarrage depuis le checkpoint actuel.
3. **Peut-on l'améliorer nettement sans réentraînement ?** **Non.**
   - Le décodage de l'application rapporte déjà 30 points de WER (0,885 → 0,59).
   - Les autres réglages testés en mémoire (normalisation, silences, débruitage, débit) ne rapportent rien.
   - Baisser les seuils de rejet ferait diminuer les « je ne vous ai pas entendu », mais augmenterait les lectures
     fausses : c'est un choix de sécurité, pas un gain.
4. **Avant de réentraîner, il faut** :
   - ajouter des données courtes et variées : Common Voice FR, ou un équivalent sous licence libre ;
   - ajouter des phrases du domaine ;
   - ajouter l'augmentation (vitesse, bruit, réverbération, micro, silences) ;
   - journaliser la perte et le WER d'entraînement ;
   - ajouter une validation courte du domaine ;
   - permettre de démarrer depuis le checkpoint actuel avec un nouveau jeu de données (aujourd'hui, `check_resume` et
     `data_id` l'interdisent).
5. **Plan optimal (From Scratch reste le modèle principal, sans aucun poids pré-entraîné extérieur)** :
   1. Corriger les notebooks 03 et 04 et `stt_train.py` (C2 à C5), avec des tests sur CPU. Pas de GPU à cette étape.
   2. Préparer environ 100 à 150 h au total : 58,5 h actuelles plus des phrases courtes de Common Voice FR (validées,
      de nombreux locuteurs), plus des phrases du domaine.
   3. **Reprendre l'apprentissage à partir du checkpoint actuel**, qui a lui-même été appris de zéro, sur les nouvelles
      données augmentées : il garde ce qu'il sait et apprend le reste. Estimation sur T4 (0,55 s par pas) : 4 à 6 h.
      Un entraînement complet depuis zéro sur environ 150 h demanderait environ 12 à 14 h.
   4. Choisir le meilleur checkpoint sur la validation du domaine, puis mesurer sur vos 36 phrases. Ce sont des données
      d'évaluation : **jamais d'entraînement** sur elles.
   5. Si le gain est insuffisant, augmenter la taille du réseau (C6) seulement à ce moment-là.

   Chaque étape GPU demande votre accord et un budget, comme les fois précédentes.

## 5. Corrections préparées le 21/12/2026 (aucun entraînement lancé)

| Cause | Correction | Où |
|---|---|---|
| C1, C2 | Common Voice FR (phrases de 1 à 10 s, au plus 20 min par voix, 60 h), phrases du domaine facultatives, banc exclu | `data_prep/stt_data.py`, notebook `03b_stt_common_voice.ipynb` |
| C3 | Variations d'enregistrement à chaque lot, reproductibles (la reprise reste exacte) | `training/stt_augment.py`, `TrainConfig.wave_augment` |
| C4 | Perte d'entraînement journalisée, WER sur 200 phrases d'entraînement à chaque validation | `Trainer.fit(probe=…)`, `TrainConfig.log_loss_every` |
| C5 | Validation courte `cv_dev` (et `domaine`) ; meilleur modèle choisi sans MLS dev | `TrainConfig.select_on` |
| Plan, étape 3 | Départ depuis le modèle actuel, vérifié par SHA-256 ; sorties `stt_scratch_v2` séparées | `Trainer.start_from`, notebook `04b_stt_scratch_v2.ipynb` |

- C6 (taille du réseau) : volontairement non modifiée. À revoir seulement si le gain est insuffisant avec plus de données.
- Tests :
  - `tests/test_stt_retrain_data.py` ;
  - `tests/test_stt_retrain.py` et `tests/test_notebooks_v2_execution.py`, qui exécutent les vraies cellules sur CPU (`RUN_CPU_TRAIN=1`).

### Corrections après l'audit du commit 8657596 (21/12/2026, aucun entraînement lancé)

| Risque | Constat | Correction |
|---|---|---|
| R1 – budget GPU | Variations : ≈ 0,9 s de CPU par lot sur le PC, faites avant chaque pas GPU, sans parallélisme. Le bruit coloré coûtait ≈ 40 ms par clip (FFT sur une longueur quelconque). | FFT sur une longueur rapide puis découpe : ≈ 6 ms par clip, ≈ 0,4 à 0,6 s par lot. Les lots suivants sont préparés dans des fils (`Trainer(workers=…)`, `WORKERS` dans le 04b) pendant que le GPU calcule ; `measure_speed` mesure avec les mêmes fils, donc le nombre de pas planifié tient compte du coût réel. Résultat identique, pas à pas, avec ou sans fils (testé, reprise comprise). |
| R2 – arrêt possible du 04b | Une phrase de `cv_dev` pouvait recouper un texte de MLS ou FLEURS train, et `check_no_leak` arrêtait le notebook. | `drop_overlap` : toute phrase d'entraînement égale à un texte de validation, ou en partageant une suite de 8 mots, est retirée de l'entraînement (jamais de la validation). Appliqué dans le 03b (Common Voice train face à `cv_dev`) et dans le 04b (toutes les sources face à toutes les validations). `check_no_leak` reste le contrôle final. |
| R3 – corpus du domaine | Une même phrase en `train` et en `validation` (voix différentes) faisait échouer `check_no_leak`. | `load_domain` retire de `train` les phrases de la validation du domaine. |

La vitesse réelle sur Colab (2 cœurs, T4) reste à mesurer : c'est le rôle de l'étape d'essai du 04b.
