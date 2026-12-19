"""Remet les commandes de démonstration dans leur état de départ (outil interne).

La base actuelle est copiée à côté avant la remise à zéro : rien n'est perdu. Fermer d'abord l'application.
"""

import argparse
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_secretary.config import load_config  # noqa: E402
from voice_secretary.orders.store import OrderStore  # noqa: E402


def reset(db: Path, seed: Path) -> Path | None:
    copy = None
    if db.exists():
        copy = db.with_name(f"{db.stem}_{time.strftime('%Y%m%d-%H%M%S')}.sqlite")
        source, target = sqlite3.connect(db), sqlite3.connect(copy)
        source.backup(target)
        source.close()
        target.close()
    store = OrderStore(db)
    store.reset_from_seed(seed)
    store.close()
    return copy


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Remet les commandes fictives dans leur état de départ (copie gardée).")
    parser.add_argument("--oui", action="store_true", help="confirme la remise à zéro ; sans cette option, rien n'est modifié")
    if not parser.parse_args().oui:
        sys.exit("Rien n'a été modifié. Pour remettre les commandes à zéro, relancer avec --oui.")
    cfg = load_config()
    saved = reset(cfg.orders_db, cfg.data_dir / "orders" / "orders_seed.json")
    print("Commandes remises à zéro." + (f" Ancienne base conservée : {saved}" if saved else ""))
