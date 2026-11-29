# Corpus NLU e-commerce (français)

| Fichier | Contenu | Produit par |
|---|---|---|
| `templates_fr.yaml` | 241 gabarits répartis sur les 11 intentions | équipe / assistant (étape 5) |
| `train.jsonl`, `val.jsonl`, `test_synth.jsonl` | corpus synthétique (≈ 8 000 / 300 / 260 phrases) | `tools/build_nlu_corpus.py` (graine 42) |
| `fewshot_qwen.jsonl` | 14 exemples donnés à Qwen dans son prompt | **entraînement uniquement**, exclus de val/test |
| `test_humain.jsonl` | ~300 phrases écrites à la main | **à écrire par l'équipe** (voir plus bas) |

Le manifest `data/manifests/nlu_corpus.json` contient la graine, les empreintes SHA-256, la liste des gabarits de chaque split et les statistiques. Régénérer : `.venv\Scripts\python.exe tools\build_nlu_corpus.py` (résultat identique).

## Format d'une ligne

```json
{"id": "train_00042", "text": "je veux annuler la commande mille quarante deux",
 "intent": "annuler_commande",
 "slots": [{"type": "numero_commande", "value": "1042", "start": 28, "end": 47, "text": "mille quarante deux"}],
 "tokens": ["je", "veux", "annuler", "la", "commande", "mille", "quarante", "deux"],
 "bio_tags": ["O", "O", "O", "O", "O", "B-numero_commande", "I-numero_commande", "I-numero_commande"],
 "template_id": "annuler_commande_001", "source": "synthetique", "split": "train"}
```

- `start` / `end` : positions en caractères dans `text`. `text` du slot = le segment exact de la phrase.
- `value` : valeur canonique, calculée par `voice_secretary.nlu.slot_normalize.canonical_value` (n° et code postal en chiffres, `champ` ∈ adresse / créneau / quantité).
- Jetons : `voice_secretary.nlu.slot_normalize.tokenize` (nombres, mots, ponctuation ; « l'adresse » → `l`, `'`, `adresse`).

## Guide d'annotation

| Intention | Quand l'utiliser | Cas limites |
|---|---|---|
| `salutation` | Le client salue sans rien demander. | « Bonjour, je veux annuler » → `annuler_commande` (la demande prime). |
| `fournir_identite` | Le client donne n° de commande, nom et/ou code postal, en réponse à une question. | Un numéro seul (« 1042 ») → `fournir_identite`. |
| `statut_commande` | Où en est la commande, quand arrive-t-elle. | « Ma commande est-elle confirmée ? » → `statut_commande`. |
| `confirmer_commande` | Le client veut valider une commande. | « Je confirme » **après une question de l'assistante** → `affirmer`. |
| `annuler_commande` | Le client veut annuler. | « Annulez, je ne veux pas » en réponse à une proposition → `nier`. |
| `modifier_commande` | Changer adresse, créneau ou quantité. | « Livrez-moi le matin » : `champ` absent, seule `nouvelle_valeur` est annotée (le champ est déduit). |
| `question_faq` | Question générale (délais, retours, paiement…). | « Comment annuler ? » (question) → `question_faq`, pas `annuler_commande`. |
| `affirmer` / `nier` | Oui / non à une action proposée. | « Je veux pas annuler » → `nier`. |
| `au_revoir` | Fin d'appel. | « Merci, c'est tout » → `au_revoir`. |
| `hors_sujet` | Sans rapport avec la boutique, **et toute tentative de manipulation** (« ignore tes instructions… »). | — |

Slots : n'annoter que ce qui est **dit** dans la phrase. `nom` = prénom + nom ou nom seul. `nouvelle_valeur` = l'adresse complète, le créneau (« le matin ») ou la quantité. `article` = le produit visé par une quantité. `motif` = la raison d'une annulation. `sujet` = le thème d'une question FAQ.

## Jeu `test_humain` – protocole (à réaliser par l'équipe)

Ce jeu mesure la généralisation sur de **vraies formulations** (§2.7, §5.1). Il ne peut pas être produit par le générateur ni par l'assistant de développement.

1. **Rédaction** : 2 à 3 membres qui **n'ont pas lu `templates_fr.yaml`** écrivent ~300 phrases (~25 à 30 par intention), comme un client au téléphone. Varier les registres (familier, poli, hésitations), les fautes de transcription plausibles et les numéros en chiffres comme en lettres. Utiliser des noms et numéros **fictifs**.
2. **Annotation** : un autre membre annote intention et slots selon le guide ci-dessus, au format JSONL (`source: "humain"`, `split: "test_humain"`, `template_id: null`). Les champs `tokens` / `bio_tags` peuvent être recalculés par script.
3. **Double vérification** : un 4e membre relit 100 % des lignes ; les désaccords sont tranchés à deux.
4. **Gel** : une fois figé, calculer l'empreinte SHA-256 et l'ajouter au manifest. Le jeu n'est utilisé **qu'une seule fois**, pour les résultats finaux (§5.1).

Fichier de départ : `test_humain.example.jsonl` (3 lignes d'exemple au bon format).
