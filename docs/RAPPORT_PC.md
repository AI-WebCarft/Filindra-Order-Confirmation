# Adaptation au PC de démonstration – rapport des changements et des mesures

> **Mise à jour du 19/12/2026.** Gradio a été retiré : l'interface unique est `app/server.py`. Les passages ci-dessous qui
> en parlent sont gardés comme historique. État actuel : [RAPPORT_FINAL.md](RAPPORT_FINAL.md).

PC : HP EliteBook 840 G4, Intel Core i7-7600U (2 cœurs / 4 threads), 8 Go de RAM (7,9 Go utilisables), SSD SATA
Samsung 256 Go, sans GPU adapté. Branche : `adaptation-pc-modeste`.

## 1. Sauvegarde (17/12/2026)
- Historique Git complet (`git bundle`) + 23 fichiers hors Git (modèle NLU scratch, journaux, résultats,
  `data/manifests_backup`) : `Mon Drive/VoiceSecretary/sauvegardes/20261217`.
- Vérifiée côté serveur Drive : SHA-256 identiques, `git fsck` sans erreur, zip intact.

## 2. Contrôles du SSD depuis Windows (lecture seule, sans droits administrateur)
| Contrôle | Résultat |
|---|---|
| État du disque et du volume (`Get-PhysicalDisk`, `Get-Disk`, `Get-Volume`) | Healthy / OK |
| Erreurs disque, stockage, NTFS (journal Système, 120 jours) | 0 |
| SMART, compteurs d'usure, `chkdsk` | Non accessibles sans administrateur |
| Arrêts inattendus (Kernel-Power 41) | 7 en 120 jours, dont 2 le 17/12, sans écran bleu, plusieurs pendant ou après une mise en veille |

Lecture : aucun signe d'anomalie critique du SSD dans ce que Windows rend visible. Les arrêts forcés relèvent de
la **veille / reprise de Windows**, pas de l'application (aucune application lancée par le projet à ces heures n'est
établie) ; ils sont à suivre séparément. Diagnostic matériel HP (F2 au démarrage) : à faire par l'utilisateur.
Aucun logiciel ne protège d'une panne du SSD : seule la sauvegarde externe protège le travail.

## 3. Causes de blocage identifiées
| Source | Constat | Traitement |
|---|---|---|
| RAM déjà prise par les autres applications | 0,8 à 1,4 Go libres seulement (navigateur ≈ 2 Go, application Claude et extensions ≈ 2,3 Go, services ≈ 1,1 Go) | Garde-fou : refus propre ; démonstration avec un seul onglet de navigateur et les outils de développement lourds fermés |
| Trois modèles gardés en mémoire en permanence | Qwen ≈ 2,4 Go + Whisper + MMS | Un seul modèle lourd à la fois, chargé à l'étape qui en a besoin ; NLU scratch par défaut |
| Audio décodé en entier par Gradio (`type="numpy"`) | Un long fichier pouvait occuper plus de 1 Go avant tout contrôle | `type="filepath"`, taille limitée par le serveur, en-tête lu avant décodage |
| PyTorch sur les 4 threads | Windows et le navigateur ne répondent plus pendant l'inférence | 2 threads |
| Tests qui entraînent sur CPU | Plusieurs minutes à 100 % du CPU | Sur demande seulement (`RUN_CPU_TRAIN=1`) |
| Veille / reprise Windows | Arrêts forcés | Hors application, à suivre |

## 4. Changements (fichier par fichier)
| Fichier | Changement |
|---|---|
| `src/voice_secretary/resources.py` (nouveau) | RAM libre et RSS (psutil, déjà une dépendance), refus `InsufficientMemory`, limitation des threads, réglages `resources`, lecture audio contrôlée (taille → en-tête → décodage borné) |
| `src/voice_secretary/service.py` | Chargement différé (`LazyModel`) : chaque modèle n'est chargé qu'au moment de son étape ; un modèle lourd décharge les autres lourds ; contrôle de RAM avant chargement ; déchargement réel (fermeture, références internes coupées, ramasse-miettes) ; Qwen déchargé après chaque comparaison ; `handle_audio_file` |
| `src/voice_secretary/registry.py` | RAM réservée par modèle (`ram_gb`) |
| `configs/config.yaml` | NLU par défaut : `nlu-scratch` ; section `resources` (2 threads, marge 0,8 Go, 1 modèle lourd, 15 Mo) |
| `app/gradio_app.py` | Les 4 onglets conservés ; audio par fichier sans décodage par Gradio ; `max_file_size` ; file d'attente limitée (1 requête lourde à la fois) ; fichiers temporaires supprimés après 1 h ; RAM affichée ; bouton « Libérer les modèles » ; refus affichés comme messages ; mode hors ligne Hugging Face ; Qwen non coché par défaut dans la comparaison |
| `pyproject.toml`, `tests/conftest.py` | Plus de cache pytest ; tests d'entraînement CPU sur demande |
| `tests/test_resources.py` (nouveau), tests du service et du journal | Un seul modèle lourd à la fois, libération vérifiée par référence faible, refus faute de RAM, Qwen déchargé après comparaison, audio refusé sans décodage |
| `tools/mesure_ram.py` (nouveau) | Mesure d'un modèle dans un processus isolé, avec le même garde-fou |

Inchangés : politique de sécurité, modèles, résultats d'évaluation, notebooks Colab (vérifié : aucun octet modifié),
onglet Journal. Rien n'a été supprimé.

## 5. Mesures réelles (17/12/2026, autres applications ouvertes)
| Mesure | Valeur |
|---|---|
| Application Gradio démarrée, aucun modèle | RSS 0,32 Go ; page servie en 0,03 s |
| NLU scratch (`tools/mesure_ram.py`) | +0,016 Go ; chargement 0,08 s ; 0,01 s par phrase |
| Conversation texte, 3 tours (NLU scratch) | ≈ 1,0 s par tour ; RSS 0,32 → 0,34 Go, stable |
| Synthèse vocale avec 1,0 Go libre | Refusée proprement (texte affiché, pas d'audio) |
| Whisper-base, MMS, Qwen | **Non mesurés** : refusés par le garde-fou (1,0 à 1,3 Go libres) |
| Suite de tests (sans entraînement CPU) | 2 398 réussis, 218 sur demande, 38 s |

## 6. Reste à faire
- Mesurer Whisper-base, MMS et Qwen avec assez de RAM libre (≈ 2 Go, ≈ 3,5 Go pour Qwen), un modèle à la fois.
- Vérifier sur ces mesures que la mémoire est rendue au système après déchargement ; sinon, processus isolé pour les
  modèles lourds.
- Conversation vocale réelle (micro du navigateur), puis plusieurs conversations successives pour détecter une fuite.
- Réactivité de Windows pendant l'inférence (2 threads).

## 7. Audit du 18/12/2026 et correctifs
- Validé par l'interface réelle : 4 onglets, conversation texte (≈ 0,8 s par tour, RAM stable), politique de
  sécurité, NLU scratch, garde-fou (refus propres), audio vérifié avant décodage, journal JSONL, onglet Journal,
  comparaison (refus de Qwen affiché), résultats d'évaluation, bouton « Libérer les modèles ».
- Modèle STT scratch copié depuis Drive dans `models/stt_scratch` (SHA-256 identiques) et détecté.
- Non validé faute de RAM (0,7 à 1,0 Go libres) : Whisper-base, STT scratch dans l'application, MMS-TTS, Qwen,
  micro du navigateur, libération et fuite avec les modèles lourds.
- Correctifs : refus STT et NLU journalisés (événement `error`) sans tour fantôme dans l'état du dialogue ;
  liste des sessions du Journal rafraîchie à l'ouverture de l'onglet ; test de disponibilité indépendant du
  contenu de `models/`. Vérifiés en conditions réelles. Tests : 2 400 réussis, 218 sur demande.
- Limite connue à traiter avant la démo : le NLU scratch comprend mal l'identité donnée en une seule phrase
  (« commande 1042, Sara Benali, code postal 20250 »).
