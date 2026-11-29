# Suivi d'avancement – AI Voice Secretary

Référence : [architecture v5](01_analyse_et_architecture.md). Mis à jour à la fin de chaque étape.

## Étapes

| # | Étape | État | Tests | Commit |
|---|---|---|---|---|
| 0 | Socle (venv 3.12, interfaces, registre, config, journal JSONL) | ✅ terminé | 29 OK | `e0411bd` |
| 1 | Gestion des commandes + règles de sécurité (§2.3) | ✅ terminé | 94 OK (dont 24 tests de sécurité) | *(ce commit)* |
| 2 | Dialogue + Qwen2.5-0.5B (texte) | ⏳ en cours | – | – |
| 3 | Whisper-base + MMS-TTS + Gradio v1 | à faire | – | – |
| 4 | Journal / visualiseur | à faire | – | – |
| 5 | Jeux de données | à faire (partie Colab soumise à approbation) | – | – |
| 6 | NLU from scratch | à faire | – | – |
| 7 | STT from scratch | à faire (entraînement GPU soumis à approbation) | – | – |
| 8 | TTS from scratch | **bloqué** : date limite non fixée | – | – |
| 9 | Évaluation comparative | à faire | – | – |

## Détail de l'étape 1
- Données fictives : `data/orders/orders_seed.json` (30 clients, 60 commandes, tous les statuts, graine 42, générées par `tools/generate_orders_seed.py`), FAQ `data/faq/faq_fr.json` (10 entrées).
- `orders/` : modèles, matrice de transitions (`rules.py`, source unique), stockage SQLite avec journal d'audit, FAQ.
- `dialogue/policy.py` : les 6 contrôles du §2.3. Le modèle propose ; Python vérifie l'identité, le statut, le changement et la confirmation explicite, puis délivre l'approbation exigée par `OrderStore.apply`.
- Tests de sécurité obligatoires : modification sans identité, commande d'un autre client, commande expédiée, « oui » sans action en attente, injection de requête, verrouillage après 3 échecs, slots invalides, défense en profondeur du stockage. Résultat : **0 écriture non autorisée**.
- Écart documenté : ajout du slot `article` (§2.4).

## Seuils d'approbation et blocages
| Sujet | Statut | Ce qu'il faut de votre part |
|---|---|---|
| Téléchargements de datasets (FLEURS, MLS, SIWIS, Common Voice) sur Colab / Drive | en attente (étape 5) | Accord + compte Google dédié (15 Go libres) |
| Compte Mozilla Data Collective (Common Voice) | en attente | Lecture et acceptation des conditions par l'équipe |
| Entraînements GPU (étapes 6 à 8) | en attente | Accord pour lancer sur Colab |
| Étape 8 (TTS scratch) | **bloquée** | Date limite à fixer |
| Compte Hugging Face (sauvegardes) | en attente | Création par l'équipe |
| Dépôt distant GitHub | non configuré | Accord explicite |
