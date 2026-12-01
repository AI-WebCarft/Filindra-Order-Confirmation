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

> ⛔ **Ne pas exécuter avant sa relecture** : jamais testé sur le vrai ZIP.

1. Ouvrir `VoiceSecretary/notebooks/05_tts_data_prep.ipynb` de la même façon. **Tout exécuter**.
2. Si la cellule 3 affiche `[]` (lien du ZIP non trouvé automatiquement) :
   - ouvrir <https://datashare.ed.ac.uk/handle/10283/2353> ;
   - clic droit sur `SiwisFrenchSpeechSynthesisDatabase.zip` → copier l'adresse du lien ;
   - la coller à la place de `COLLER_ICI_LE_LIEN_DU_ZIP` dans la cellule suivante ;
   - relancer à partir de cette cellule.
3. Le notebook affiche l'**arborescence réelle du ZIP** et les formats audio (attendus : 44,1 kHz, mono, 16 bits). S'il signale « Parties non détectées », s'arrêter et m'envoyer l'affichage.

## 4. Me renvoyer les résultats (petits fichiers texte uniquement)

À la fin, dans Drive, télécharger le dossier **`VoiceSecretary/manifests`** (quelques Mo, sans audio) et le copier par-dessus `data/manifests/` dans le dépôt local. Il contiendra notamment :
- `fleurs/fleurs_fr_fr.csv`
- `mls_plan_b/` : `segments_selectionnes.csv`, `shards.csv`, `totaux_par_locuteur.csv`, `RESUME.md`, `dev_manifest.csv`, `test_manifest.csv`
- `siwis/siwis_neut_manifest.csv`

Copiez aussi les **sorties affichées** par les sections « Décodage Opus » (03) et « Inventaire du ZIP » (05). Je mettrai alors à jour la documentation (incertitudes résolues, durées mesurées, budget Drive réel) et je versionnerai les manifests.

**Ne pas** télécharger l'audio (`VoiceSecretary/data/`) sur le PC : il reste sur Drive (§4.1).

## Rappels de sécurité
- Rien n'est publié : les fichiers restent sur le Drive du compte dédié.
- Aucun compte Mozilla Data Collective n'est nécessaire à cette étape : on applique le **plan B** (MLS). La porte de décision Common Voice (§4.2 b) pourra être réexaminée plus tard.
- Budget Drive (§4.5) : le notebook affiche l'occupation du dossier à chaque étape. Alerte à 10,4 Go.
