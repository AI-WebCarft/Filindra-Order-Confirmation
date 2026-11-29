"""Construit le corpus NLU e-commerce (§4.3, §5.1) à partir de data/nlu/templates_fr.yaml.

Usage : .venv\\Scripts\\python.exe tools\\build_nlu_corpus.py

Sorties (versionnées) :
  data/nlu/train.jsonl, val.jsonl, test_synth.jsonl
  data/manifests/nlu_corpus.json   (graine, empreintes SHA-256, statistiques, gabarits par split)

Règles anti-fuite :
- découpage PAR GABARIT, stratifié par intention (80 / 10 / 10) ;
- une partie des valeurs de slots (noms, articles, rues, motifs, sujets) est réservée au test ;
- aucune phrase de val/test n'apparaît en train ; les exemples few-shot de Qwen sont exclus de val/test.
Le jeu `test_humain` est écrit à la main par l'équipe (voir data/nlu/README.md).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from voice_secretary.nlu.slot_normalize import bio_tags, canonical_value  # noqa: E402
from voice_secretary.text.normalize import fold  # noqa: E402
from voice_secretary.text.numbers import int_to_words  # noqa: E402

SEED = 42
SAMPLES = {"train": 60, "val": 16, "test": 16}
NLU_DIR = ROOT / "data" / "nlu"

# ---------------------------------------------------------------------- réservoirs de valeurs
# Trois réservoirs DISJOINTS (train, val, test) : val mesure vraiment la généralisation à des valeurs
# jamais vues (noms, articles, rues, motifs, sujets) ; test garde ses propres valeurs réservées.
# Les noms des clients fictifs de data/orders/orders_seed.json (Benali, El Amrani, Martin…) ne figurent
# dans AUCUN réservoir : les scénarios bout en bout ne bénéficient d'aucune fuite.
TRAIN_FIRST = ["Paul", "Nadia", "Julie", "Karim", "Lucie", "Omar", "Claire", "Mehdi", "Sophie", "Yassine",
               "Emma", "Hicham", "Laura", "Amine", "Marie", "Samir", "Pauline", "Ilyas", "Thierry", "Rachid",
               "Nora", "Hugo", "Kenza", "Julien", "Imane", "Bruno", "Aya", "Victor", "Siham", "Louis",
               "Meryem", "Arthur", "Houda", "Raphaël", "Ghita", "Théo", "Loubna", "Maxime", "Asmae", "Jules"]
TRAIN_LAST = ["Girardin", "Cherkaoui", "Morel", "Bensaid", "Perrin", "Lahrichi", "Dupuis", "Bennour", "Garnier",
              "Bouzid", "Rousseau", "Tahiri", "Chevalier", "Belkacem", "Lefort", "Naciri", "Renaud", "Mansouri",
              "Fontaine", "Ouali", "Durand", "Benjelloun", "Petit", "El Ouardi", "Leroy", "Sefrioui", "Garcia",
              "Benkirane", "Roussel", "El Hamdaoui", "Brunet", "Lamrani", "Picard", "Skalli", "Vidal", "Bakkali",
              "Colin", "Nejjar", "Masson", "Tounsi"]
NAMES = (
    [f"{f} {l}" for f in TRAIN_FIRST for l in TRAIN_LAST] + TRAIN_LAST,
    ["Yasmine Hajji", "Olivier Carre", "Salma Jebli", "Etienne Marin", "Khadija Raiss", "Hamid Zerouali",
     "Benoit", "Lhassani"],
    ["Inès Marchand", "Adil Sbai", "Léa Bertin", "Soufiane Kabbaj", "Anaïs Collet", "Nordine Fikri",
     "Lefebvre", "Zouhair", "Gauthier"],
)
PRODUCTS = (
    ["casque audio", "souris sans fil", "clavier", "chargeur", "enceinte bluetooth", "montre connectée",
     "câble hdmi", "lampe de bureau", "sac à dos", "gourde", "coque de téléphone", "batterie externe"],
    ["tapis de souris", "webcam", "écouteurs"],
    ["tablette graphique", "disque dur", "manette de jeu", "micro", "support d'écran"],
)
STREETS = (
    ["rue des Lilas", "avenue Hassan II", "boulevard Voltaire", "rue de la Paix", "avenue Mohammed V",
     "rue Victor Hugo", "rue du Commerce", "boulevard Zerktouni"],
    ["rue Pasteur", "avenue de la République"],
    ["rue des Écoles", "boulevard Anfa", "impasse des Tilleuls"],
)
CITIES = [("20250", "Casablanca"), ("10000", "Rabat"), ("75011", "Paris"), ("69003", "Lyon"),
          ("13001", "Marseille"), ("31000", "Toulouse"), ("90000", "Tanger"), ("33000", "Bordeaux"),
          ("59000", "Lille"), ("44000", "Nantes"), ("40000", "Marrakech"), ("30000", "Fès")]
MOTIFS = (
    ["j'ai trouvé moins cher ailleurs", "je me suis trompé d'article", "le délai est trop long",
     "je n'en ai plus besoin", "j'ai commandé deux fois"],
    ["le prix a changé", "c'était une erreur"],
    ["je déménage à l'étranger", "mon budget a changé", "le produit ne convient plus"],
)
SUJETS = (
    ["les délais de livraison", "les frais de livraison", "le remboursement", "les retours",
     "les moyens de paiement", "la garantie", "le suivi du colis", "les horaires du service client",
     "le paiement à la livraison"],
    ["la livraison gratuite", "les échanges", "les conditions d'annulation"],
    ["le délai de remboursement", "la procédure de retour", "le paiement par carte", "la garantie des produits"],
)
CHAMP_ADRESSE = ["l'adresse", "l'adresse de livraison", "mon adresse", "l'adresse de ma commande"]
CHAMP_CRENEAU = ["le créneau", "le créneau de livraison", "l'horaire de livraison", "l'heure de livraison"]
CHAMP_QUANTITE = ["la quantité", "le nombre", "la quantité commandée"]
CRENEAUX = ["le matin", "l'après-midi", "en soirée", "le soir", "en matinée", "dans l'après-midi"]

PREFIXES = ["bonjour, ", "alors ", "euh ", "écoutez, ", "voilà, ", "oui bonjour, "]
SUFFIXES = [" s'il vous plaît", " merci", " svp", ", merci d'avance"]
NO_PREFIX_INTENTS = {"salutation", "affirmer", "nier", "au_revoir"}   # préfixes ambigus pour ces intentions
# Variations propres aux intentions courtes (sans variable), pour qu'elles ne soient pas sous-représentées.
SHORT_DECOR = {
    "affirmer": (["", "euh ", "bon ", "alors ", "ah ", "eh bien "],
                 ["", " merci", " madame", " s'il vous plaît", " allez-y", ", c'est bon", " je confirme", " parfait"]),
    "nier": (["", "euh ", "ah ", "bon ", "hum "],
             ["", " merci", " madame", ", laissez tomber", ", on arrête", " finalement", ", pas comme ça"]),
    "salutation": (["", "allô ", "oui ", "euh "],
                   ["", " madame", " monsieur", ", comment allez-vous", ", j'ai besoin d'aide"]),
    "au_revoir": (["", "bon ", "ok ", "très bien ", "parfait "],
                  ["", " madame", ", bonne journée", ", à la prochaine", ", merci encore"]),
}
SHORT_SAMPLES = {"train": 25, "val": 8, "test": 8}


class Pools:
    def __init__(self, split: str) -> None:
        i = {"train": 0, "val": 1, "test": 2}[split]
        self.names, self.products = NAMES[i], PRODUCTS[i]
        self.streets, self.motifs, self.sujets = STREETS[i], MOTIFS[i], SUJETS[i]


def _numero(rng: random.Random) -> str:
    n = rng.randint(1001, 9999)
    r = rng.random()
    if r < 0.25:
        return int_to_words(n).replace("-", " ")         # sortie STT en lettres
    if r < 0.35:
        return f"{n // 1000 * 1000} {n % 1000}" if n % 1000 else str(n)   # « 1000 42 »
    return str(n)


def _code_postal(rng: random.Random) -> str:
    cp = rng.choice(CITIES)[0]
    r = rng.random()
    if r < 0.15:
        return int_to_words(int(cp)).replace("-", " ")
    if r < 0.30:
        return f"{cp[:2]} {cp[2:]}"
    return cp


def _quantite(rng: random.Random) -> str:
    n = rng.randint(2, 10)
    return int_to_words(n) if rng.random() < 0.6 else str(n)


def _adresse(rng: random.Random, pools: Pools) -> str:
    cp, city = rng.choice(CITIES)
    return f"{rng.randint(1, 150)} {rng.choice(pools.streets)}, {cp} {city}"


# variable → (type de slot, générateur)
def _fillers(rng: random.Random, pools: Pools):
    return {
        "numero_commande": ("numero_commande", lambda: _numero(rng)),
        "nom": ("nom", lambda: rng.choice(pools.names)),
        "code_postal": ("code_postal", lambda: _code_postal(rng)),
        "article": ("article", lambda: rng.choice(pools.products)),
        "motif": ("motif", lambda: rng.choice(pools.motifs)),
        "sujet": ("sujet", lambda: rng.choice(pools.sujets)),
        "champ_adresse": ("champ", lambda: rng.choice(CHAMP_ADRESSE)),
        "champ_creneau": ("champ", lambda: rng.choice(CHAMP_CRENEAU)),
        "champ_quantite": ("champ", lambda: rng.choice(CHAMP_QUANTITE)),
        "nv_adresse": ("nouvelle_valeur", lambda: _adresse(rng, pools)),
        "nv_creneau": ("nouvelle_valeur", lambda: rng.choice(CRENEAUX)),
        "nv_quantite": ("nouvelle_valeur", lambda: _quantite(rng)),
    }


_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def _stt_style(piece: str) -> str:
    """Style « sortie de STT » : minuscules, sans ponctuation finale ni virgules."""
    return re.sub(r"[,?!.;]", "", piece.lower())


def realize(template: str, intent: str, rng: random.Random, pools: Pools) -> dict:
    fillers = _fillers(rng, pools)
    stt = rng.random() < 0.5
    pieces: list[tuple[str, str | None]] = []     # (texte, type de slot ou None)
    no_vars = not _PLACEHOLDER.search(template)
    if intent not in NO_PREFIX_INTENTS and rng.random() < (0.6 if no_vars else 0.2):
        pieces.append((rng.choice(PREFIXES), None))
    pos = 0
    for m in _PLACEHOLDER.finditer(template):
        pieces.append((template[pos:m.start()], None))
        slot_type, gen = fillers[m.group(1)]
        pieces.append((gen(), slot_type))
        pos = m.end()
    pieces.append((template[pos:], None))
    if intent not in NO_PREFIX_INTENTS and rng.random() < (0.5 if no_vars else 0.15):
        pieces.append((rng.choice(SUFFIXES), None))
    if intent in SHORT_DECOR:
        pre, suf = SHORT_DECOR[intent]
        pieces.insert(0, (rng.choice(pre), None))
        pieces.append((rng.choice(suf), None))

    text, slots = "", []
    for piece, slot_type in pieces:
        if stt:
            piece = _stt_style(piece) if slot_type is None else piece.lower()
        # contractions : « de le » → « du », « à les » → « aux »… (l'article sort du segment du slot)
        for prep, art, contracted in (("de", "le", "du"), ("de", "les", "des"), ("à", "le", "au"), ("à", "les", "aux")):
            if text.lower().endswith(f" {prep} ") and piece.lower().startswith(f"{art} "):
                text = text[: -len(prep) - 1] + contracted + " "
                piece = piece[len(art) + 1:]
                break
        start = len(text)
        text += piece
        if slot_type is not None:
            value = canonical_value(slot_type, piece)
            slots.append({"type": slot_type, "value": value, "start": start, "end": len(text), "text": piece})
    # espaces doubles éventuels (pièces vides), sans décaler les segments : on ne touche qu'aux bords
    tokens, tags = bio_tags(text, [(s["type"], s["start"], s["end"]) for s in slots])
    return {"text": text, "intent": intent, "slots": slots, "tokens": tokens, "bio_tags": tags}


def split_templates(templates: dict[str, list[str]], rng: random.Random) -> dict[str, dict[str, list[tuple[str, str]]]]:
    out: dict[str, dict[str, list]] = {"train": defaultdict(list), "val": defaultdict(list), "test": defaultdict(list)}
    for intent, items in templates.items():
        ids = [(f"{intent}_{i:03d}", t) for i, t in enumerate(items)]
        rng.shuffle(ids)
        n = len(ids)
        n_test = max(1, round(n * 0.1))
        n_val = max(1, round(n * 0.1))
        out["test"][intent] = ids[:n_test]
        out["val"][intent] = ids[n_test:n_test + n_val]
        out["train"][intent] = ids[n_test + n_val:]
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    rng = random.Random(SEED)
    templates = yaml.safe_load((NLU_DIR / "templates_fr.yaml").read_text(encoding="utf-8"))
    fewshot = {fold(json.loads(line)["text"]) for line in
               (NLU_DIR / "fewshot_qwen.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()}
    plan = split_templates(templates, rng)

    files = {"train": "train.jsonl", "val": "val.jsonl", "test": "test_synth.jsonl"}
    seen_train: set[str] = set()
    manifest = {"seed": SEED, "samples_per_template": SAMPLES, "splits": {}}
    for split in ("train", "val", "test"):
        pools = Pools(split)
        records, seen = [], set()
        for intent, items in plan[split].items():
            for template_id, template in items:
                n_vars = len(_PLACEHOLDER.findall(template))
                if n_vars:
                    n = SAMPLES[split]
                elif intent in SHORT_DECOR:
                    n = SHORT_SAMPLES[split]
                else:
                    n = SAMPLES[split] // 2           # gabarit sans variable : variantes par préfixe / suffixe / style
                kept = 0
                for _ in range(n * 8):            # essais en surnombre, puis dédoublonnage
                    if kept >= n:
                        break
                    rec = realize(template, intent, rng, pools)
                    key = fold(rec["text"])
                    if key in seen or (split != "train" and (key in seen_train or key in fewshot)):
                        continue
                    seen.add(key)
                    rec.update({"template_id": template_id, "source": "synthetique", "split": split})
                    records.append(rec)
                    kept += 1
        rng.shuffle(records)
        for i, r in enumerate(records):
            r["id"] = f"{split}_{i:05d}"
        if split == "train":
            seen_train = seen
        path = NLU_DIR / files[split]
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for r in records:
                f.write(json.dumps({"id": r.pop("id"), **r}, ensure_ascii=False) + "\n")
        manifest["splits"][split] = {
            "file": f"data/nlu/{files[split]}",
            "sha256": sha256(path),
            "examples": len(records),
            "templates": sorted(t for items in plan[split].values() for t, _ in items),
            "by_intent": dict(sorted(Counter(r["intent"] for r in records).items())),
            "by_slot": dict(sorted(Counter(s["type"] for r in records for s in r["slots"]).items())),
        }
        print(f"{split:5s} : {len(records):5d} exemples, {len(manifest['splits'][split]['templates'])} gabarits")
    out = ROOT / "data" / "manifests" / "nlu_corpus.json"
    out.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Manifest : {out}")


if __name__ == "__main__":
    main()
