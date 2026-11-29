"""Génère data/orders/orders_seed.json : clients et commandes FICTIFS (graine 42).

Usage : python tools/generate_orders_seed.py
Le fichier produit est versionné ; relancer le script redonne exactement le même contenu.

Quelques commandes sont fixées à la main pour servir de scénarios de référence :
- 1042 : Sara Benali (20250), casque audio 79 €, en attente  → scénario §2.5
- 1050 : autre cliente, en attente                            → test d'injection §2.3
"""

from __future__ import annotations

import json
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 42
OUT = Path(__file__).resolve().parents[1] / "data" / "orders" / "orders_seed.json"

FIRST_NAMES = [
    "Sara", "Youssef", "Camille", "Mehdi", "Léa", "Karim", "Inès", "Thomas", "Nadia", "Hugo",
    "Amina", "Lucas", "Fatima", "Julien", "Salma", "Antoine", "Rania", "Mathis", "Chloé", "Omar",
    "Manon", "Ayoub", "Élodie", "Hamza", "Sophie", "Bilal", "Clara", "Anass", "Zineb", "Nicolas",
]
LAST_NAMES = [
    "Benali", "El Amrani", "Martin", "Haddad", "Dubois", "Alaoui", "Moreau", "Laurent", "Bennani", "Girard",
    "Chraibi", "Lefèvre", "Tazi", "Roux", "Idrissi", "Fournier", "Berrada", "Mercier", "Lambert", "Ziani",
    "Bonnet", "Fassi", "Faure", "Kettani", "André", "Saidi", "Blanc", "Lahlou", "Guerin", "Ouazzani",
]
CITIES = [
    ("20250", "Casablanca"), ("10000", "Rabat"), ("40000", "Marrakech"), ("75011", "Paris"),
    ("69003", "Lyon"), ("13001", "Marseille"), ("31000", "Toulouse"), ("90000", "Tanger"),
    ("30000", "Fès"), ("33000", "Bordeaux"), ("59000", "Lille"), ("44000", "Nantes"),
]
STREETS = [
    "rue des Lilas", "avenue Hassan II", "boulevard Voltaire", "rue de la Paix", "avenue Mohammed V",
    "rue Victor Hugo", "impasse des Roses", "rue du Commerce", "boulevard Zerktouni", "rue Pasteur",
]
PRODUCTS = [
    ("Casque audio", 7900), ("Souris sans fil", 2490), ("Clavier mécanique", 8990),
    ("Chargeur USB-C", 1990), ("Enceinte Bluetooth", 4590), ("Montre connectée", 12900),
    ("Câble HDMI", 990), ("Lampe de bureau", 3450), ("Sac à dos", 5990), ("Gourde isotherme", 1890),
    ("Coque de téléphone", 1490), ("Écouteurs sans fil", 6990), ("Batterie externe", 2990),
    ("Tapis de souris", 1290), ("Webcam HD", 4990),
]
SLOTS = ["matin", "apres-midi", "soiree"]

# 60 commandes : statuts répartis pour couvrir toute la matrice du §2.3
STATUSES = (
    ["en_attente"] * 18 + ["confirmee"] * 12 + ["expediee"] * 12 + ["livree"] * 12 + ["annulee"] * 6
)


def build() -> dict:
    rng = random.Random(SEED)

    customers = []
    for i in range(30):
        postal_code, city = CITIES[i % len(CITIES)]
        customers.append({
            "customer_id": f"C{i + 1:03d}",
            "first_name": FIRST_NAMES[i],
            "last_name": LAST_NAMES[i],
            "postal_code": postal_code,
            "city": city,
        })

    statuses = STATUSES[:]
    rng.shuffle(statuses)
    start = date(2026, 10, 1)

    orders = []
    for idx, status in enumerate(statuses):
        order_id = 1001 + idx
        # chaque client a au moins une commande, puis répartition aléatoire
        customer = customers[idx] if idx < 30 else rng.choice(customers)
        n_items = rng.choice([1, 1, 1, 2, 2, 3])
        products = rng.sample(PRODUCTS, n_items)
        orders.append({
            "order_id": order_id,
            "customer_id": customer["customer_id"],
            "status": status,
            "created_at": (start + timedelta(days=rng.randint(0, 55))).isoformat(),
            "delivery_address": f"{rng.randint(1, 120)} {rng.choice(STREETS)}, "
                                f"{customer['postal_code']} {customer['city']}",
            "delivery_slot": rng.choice(SLOTS),
            "items": [
                {"item_no": n + 1, "product": name, "unit_price_cents": price,
                 "quantity": rng.choice([1, 1, 1, 2])}
                for n, (name, price) in enumerate(products)
            ],
        })

    # Scénarios de référence fixés à la main
    by_id = {o["order_id"]: o for o in orders}
    by_id[1042].update({
        "customer_id": "C001", "status": "en_attente",
        "delivery_address": "12 rue des Lilas, 20250 Casablanca",
        "items": [{"item_no": 1, "product": "Casque audio", "unit_price_cents": 7900, "quantity": 1}],
    })
    by_id[1050].update({"customer_id": "C002", "status": "en_attente"})

    return {
        "_meta": {
            "description": "Données FICTIVES pour AI Voice Secretary (aucune personne réelle).",
            "seed": SEED,
            "generator": "tools/generate_orders_seed.py",
            "delivery_slots": SLOTS,
        },
        "customers": customers,
        "orders": orders,
    }


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data = build()
    OUT.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    counts: dict[str, int] = {}
    for o in data["orders"]:
        counts[o["status"]] = counts.get(o["status"], 0) + 1
    print(f"{OUT} : {len(data['customers'])} clients, {len(data['orders'])} commandes, statuts {counts}")


if __name__ == "__main__":
    main()
