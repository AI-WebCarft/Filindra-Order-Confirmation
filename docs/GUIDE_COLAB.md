# Guide Colab – étape 5 (téléchargement et préparation des données)

Approbation donnée le 29/11/2026 pour les téléchargements de l'étape 5 (§4.1, §4.2). Ce guide couvre **uniquement** les notebooks **03** (STT : FLEURS + MLS plan B) et **05** (TTS : SIWIS).
Le notebook **04** (entraînement GPU du STT) reste soumis à une approbation séparée.

Durée totale estimée : **1 à 2 h** (davantage si la lecture distante est impossible ; non mesuré), surtout du téléchargement, à lancer sans surveiller en continu. Aucun GPU n'est nécessaire pour l'étape 5 : l'environnement CPU gratuit de Colab suffit.

## 0. À faire une seule fois (vous seul·e)

1. **Compte Google dédié au projet** (§4.5). Ne pas utiliser un compte personnel : les 15 Go gratuits sont partagés avec Gmail et Photos.
2. Vérifier sur <https://one.google.com/storage> que **15 Go sont libres**.
3. Ce compte sert seulement à Drive et Colab. Aucun mot de passe ni jeton n'est à saisir dans les notebooks : Colab demande simplement l'autorisation d'accéder au Drive du compte connecté.

## 1. Déposer le dossier de travail sur Drive

1. Sur le PC, générer le paquet (déjà fait, à refaire si le dépôt change) :
   ```powershell
   .\.venv\Scripts\python.exe tools\make_colab_bundle.py
   ```
2. Décompresser `dist\VoiceSecretary_colab.zip`. On obtient un dossier `VoiceSecretary` (≈ 30 Ko : manifests + notebooks, **aucune donnée personnelle, aucun secret**).
3. Dans <https://drive.google.com>, avec le compte dédié : glisser le dossier `VoiceSecretary` à la racine de **Mon Drive**.
   Le chemin doit être exactement `Mon Drive/VoiceSecretary/manifests/…`, car les notebooks l'attendent.

## 2. Notebook 03 – STT (FLEURS + MLS plan B)

> ✅ **Exécuté et vérifié le 01/12/2026** : ne pas le relancer. Section conservée pour la reproductibilité.

1. Dans Drive : `VoiceSecretary/notebooks/03_stt_data_prep.ipynb` → clic droit → **Ouvrir avec → Google Colaboratory**.
2. **Exécution → Tout exécuter**. À la première cellule, accepter « Autoriser l'accès à Google Drive ».
3. Ce qui se passe :
   - **FLEURS** (≈ 2,9 Go, disque Colab) : seul le manifest est gardé (`manifests/fleurs/fleurs_fr_fr.csv`). Rien n'est stocké sur Drive.
   - **MLS** :
     - passe 1 : il lit les métadonnées des 34 fichiers (sans audio) et calcule la sélection exacte. Si Colab affiche « lecture distante impossible », il télécharge chaque fichier pour cette passe : c'est prévu, mais le transfert MLS double (≈ 34 Go) ;
     - passe 2 : il télécharge les fichiers un par un (≈ 0,5 Go chacun), garde l'audio retenu et supprime chaque fichier. L'espace libre affiché doit rester stable ;
     - il garde ≈ 48 h d'audio Opus sur Drive (≈ 0,8 Go estimés).
   - **Contrôles** :
     - le plafond de 45 min par locuteur doit être respecté (une vérification bloque le notebook sinon) ;
     - **décodage Opus et fréquence d'échantillonnage**, à vérifier avant tout entraînement (section 7) ;
     - téléchargement de MLS dev/test (2 × 157 Mo).
4. **Si la session est coupée** : rouvrir le notebook et refaire « Tout exécuter ». Les fichiers déjà terminés sont vérifiés puis sautés ; seul celui qui était en cours est retéléchargé.
5. **Si une vérification échoue** (« lignes au lieu de », « plafond dépassé », « ne correspondent pas à l'index »…) : **ne pas contourner**. Copier le message d'erreur et me l'envoyer.

## 3. Notebook 05 – TTS (SIWIS)

> ⚠️ **Version du 01/12/2026 uniquement** : l'ancienne version ne fonctionne pas. Remplacer d'abord `VoiceSecretary/notebooks/05_tts_data_prep.ipynb` sur Drive. Découpage validé : 90 / 5 / 5 %.

1. Ouvrir `VoiceSecretary/notebooks/05_tts_data_prep.ipynb` de la même façon, sans GPU. **Exécution → Tout exécuter**. Aucun lien à coller.
2. Ce qui se passe :
   - téléchargement du ZIP (2,87 Go) sur le disque Colab, repris après une coupure réseau ; taille et MD5 officiels vérifiés ;
   - contrôle de tous les enregistrements neutres (8 175, 44,1 kHz mono 16 bits) et de leurs textes ;
   - conversion en FLAC 22,05 kHz, par parts de 500, sur Drive (≈ 1 Go estimé) ;
   - relecture complète depuis Drive, puis suppression du ZIP temporaire.
3. **Si la session est coupée** : refaire « Tout exécuter ». Les parts terminées sont vérifiées puis sautées ; le ZIP est retéléchargé s'il manque des parts.
4. **Si une erreur s'affiche** : ne pas contourner, copier le message et me l'envoyer.
5. À la fin : m'envoyer le résumé affiché, et écouter les quelques extraits (texte et audio correspondent-ils ?).

### Accès refusé (HTTP 403 ou autre 4xx)

Constat du 01/12/2026 : 403 depuis Colab, alors que la même requête (URL, en-têtes, code) est acceptée depuis le PC (206/200, 4 octets lus). Cause **probable, non prouvée** : filtrage du réseau de Colab par DataShare. **Ne pas** changer de User-Agent, passer par un VPN/proxy, recréer des sessions en boucle ni utiliser un miroir.

1. Remplacer le notebook 05 sur Drive, **redémarrer la session** (Exécution → Redémarrer la session), puis « Tout exécuter » **une seule fois**. En cas de refus, il s'arrête après une requête et affiche un diagnostic : me l'envoyer.
2. Si le refus persiste, deux voies autorisées :
   - **A – Demander à DataShare** (contact du site) si le téléchargement automatisé depuis Google Colab est permis.
   - **B – Dépôt manuel** (à approuver : 2,87 Go transitent par un ordinateur) : télécharger le ZIP dans un navigateur depuis <https://datashare.ed.ac.uk/handle/10283/2353>, puis le déposer dans `VoiceSecretary/depot/SiwisFrenchSpeechSynthesisDatabase.zip` (nom exact). Le notebook l'utilise sans réseau, après contrôle de la taille et du MD5. Prévoir **4,4 Go libres** sur Drive (2,87 + 1,5). Le notebook ne supprime jamais ce dépôt : le supprimer à la main après vérification du résultat.

## 3 bis. Notebook 04 – entraînement STT (⛔ accord GPU séparé requis)

1. Remplacer `VoiceSecretary/notebooks/04_stt_scratch_train.ipynb` sur Drive (version du 01/12/2026) et attendre la vérification de la copie.
2. **Essai (1 h de GPU au plus)**, après accord : environnement GPU, puis `GPU_APPROUVE = True` et `HOURS_BUDGET = 1.0`. Laisser `ETAPE = "essai"` et `EVALUER_TEST = False`. « Tout exécuter » vérifie M0, la vitesse, la mémoire et la reprise réelle, puis s'arrête sur `EssaiTermine` : ce n'est pas une erreur. Envoyer l'affichage et `checkpoints/stt_scratch/vitesse.json`.
   **Entraînement**, après un second accord : `ETAPE = "entrainement"` et `HOURS_BUDGET = <total approuvé, essai compris>`.
3. **Tout exécuter.** Session coupée : même réglage, « Tout exécuter » à nouveau. Erreur : ne rien supprimer, envoyer le message.
4. Le nombre de pas est fixé au premier lancement de l'étape entraînement (l'essai ne le fige pas). Si un GPU plus lent est attribué ensuite, l'entraînement peut s'arrêter au budget avant la fin prévue : le signaler.
5. Le test final (`EVALUER_TEST = True`) se fait une fois, à la toute fin, sur décision. Il verrouille l'entraînement. 0,5 h de budget lui est réservée.

## 3 ter. Réentraînement du STT (21/12/2026) – notebooks 03b et 04b (⛔ accords séparés)

Pourquoi : voir `docs/DIAGNOSTIC_STT_SCRATCH.md` (WER 0,62 dès la validation, aucune phrase courte, aucune variation de micro). Les notebooks 03 et 04 restent la trace du premier entraînement : ne pas les relancer.

1. **03b – Common Voice FR** (accord : téléchargement de plusieurs dizaines de Go sur le **disque Colab**, ≈ 1,5 Go écrits sur Drive, aucun GPU).
   - Sur la page Common Voice de Mozilla, **vous** acceptez les conditions et récupérez le lien de l'archive française. Licence : CC0.
   - Dans le notebook : `CV_APPROUVE = True`, `CV_URL = "<lien>"`, puis « Tout exécuter ».
   - Résultat sur Drive : `data/common_voice_fr/` (parts vérifiées par SHA-256) et `manifests/common_voice_fr/manifest_parts.json`.
   - Exclusions automatiques : les phrases du banc de 36, des validations et des tests. `test.tsv` n'est jamais lu.
   - Les phrases de Common Voice train qui recoupent `cv_dev` (texte identique ou 8 mots consécutifs) sont écartées ; leur nombre est affiché.
2. **Phrases du domaine** (facultatif, avec consentement) : sur Drive, `data/domaine/manifest.csv` avec les colonnes `fichier, texte, locuteur, jeu` (`train` ou `validation`) et les WAV à côté.
   - Une voix du banc d'évaluation (`L01`…) est refusée : le banc doit rester une mesure sur une voix inconnue.
   - Une même voix ne peut pas être à la fois en `train` et en `validation`.
   - Une phrase de `validation` n'est jamais apprise, même lue par une autre voix.
3. **04b – réentraînement** (accord GPU, **budget distinct** : `checkpoints/gpu_stt_v2.json`).
   - Prérequis : `models/stt_scratch/` (le modèle actuel) doit être sur Drive. Il est vérifié par SHA-256 et n'est jamais modifié.
   - Mêmes étapes que le 04 : d'abord `ETAPE = "essai"` avec `HOURS_BUDGET = 1.0`, renvoyer l'affichage ; ensuite `ETAPE = "entrainement"`, après un second accord.
   - L'essai mesure la vitesse réelle d'un pas, variations comprises (préparées en avance dans `WORKERS` fils) : le budget d'entraînement se décide à partir de cette mesure.
   - Résultats :
     - `checkpoints/stt_scratch_v2/`, avec `journal_entrainement.jsonl` (perte, WER d'entraînement et WER de validation) et `comparaison_v1_v2.json` ;
     - `models/stt_scratch_v2/`.
   - Me renvoyer le journal, la comparaison et le dossier `models/stt_scratch_v2/`. Le nouveau modèle sera mesuré sur vos 36 enregistrements avant de remplacer quoi que ce soit dans l'application.

## 4. Me renvoyer les résultats (petits fichiers texte uniquement)

À la fin, dans Drive, télécharger le dossier **`VoiceSecretary/manifests`** (quelques Mo, sans audio) et le copier par-dessus `data/manifests/` dans le dépôt local. Il contiendra notamment :
- `fleurs/fleurs_fr_fr.csv`
- `mls_plan_b/` : `segments_selectionnes.csv`, `shards.csv`, `totaux_par_locuteur.csv`, `RESUME.md`, `dev_manifest.csv`, `test_manifest.csv`
- `siwis/` : `siwis_neut_manifest.csv`, `siwis_neut_manifest.json`, `RESUME.json`, `parts/`

Copiez aussi les **sorties affichées** par les sections « Décodage Opus » (03) et le résumé final (05). Je mettrai alors à jour la documentation (incertitudes résolues, durées mesurées, budget Drive réel) et je versionnerai les manifests.

**Ne pas** télécharger l'audio (`VoiceSecretary/data/`) sur le PC : il reste sur Drive (§4.1).

## Rappels de sécurité
- Rien n'est publié : les fichiers restent sur le Drive du compte dédié.
- Aucun compte Mozilla Data Collective n'est nécessaire à cette étape : on applique le **plan B** (MLS). La porte de décision Common Voice (§4.2 b) pourra être réexaminée plus tard.
- Budget Drive (§4.5) : le notebook affiche l'occupation du dossier à chaque étape. Alerte à 10,4 Go.
