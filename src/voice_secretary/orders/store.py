"""Stockage SQLite des commandes fictives.

Lecture libre pour le code Python ; écriture UNIQUEMENT via `apply(action, approval)`,
qui revérifie l'approbation et la matrice de transitions puis journalise l'écriture
dans `audit_log` (contrôle n° 6 du §2.3).
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from voice_secretary.orders.actions import (
    ConcurrentChangeError,
    REQUIRED_CHECKS,
    ActionType,
    Approval,
    OrderAction,
    UnauthorizedWriteError,
)
from voice_secretary.orders.models import (
    MAX_QUANTITY,
    MIN_QUANTITY,
    Customer,
    Order,
    OrderItem,
    OrderStatus,
)
from voice_secretary.orders.rules import check_transition, resulting_status

_SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    customer_id TEXT PRIMARY KEY,
    first_name  TEXT NOT NULL,
    last_name   TEXT NOT NULL,
    postal_code TEXT NOT NULL,
    city        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS orders (
    order_id         INTEGER PRIMARY KEY,
    customer_id      TEXT NOT NULL REFERENCES customers(customer_id),
    status           TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    delivery_address TEXT NOT NULL,
    delivery_slot    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS order_items (
    order_id         INTEGER NOT NULL REFERENCES orders(order_id),
    item_no          INTEGER NOT NULL,
    product          TEXT NOT NULL,
    unit_price_cents INTEGER NOT NULL,
    quantity         INTEGER NOT NULL,
    PRIMARY KEY (order_id, item_no)
);
CREATE TABLE IF NOT EXISTS audit_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp   TEXT NOT NULL,
    session_id  TEXT NOT NULL,
    turn        INTEGER NOT NULL,
    model_name  TEXT NOT NULL,
    order_id    INTEGER NOT NULL,
    action      TEXT NOT NULL,
    before_json TEXT NOT NULL,
    after_json  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS identity_failures (
    order_id INTEGER NOT NULL,
    at       REAL NOT NULL
);
"""


#: échecs d'identité sur une même commande, tous appels confondus, avant un blocage temporaire
ORDER_LOCK_FAILURES = 3
ORDER_LOCK_SECONDS = 30 * 60


class OrderStore:
    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        # Le serveur appelle le stockage depuis son fil des modèles : connexion partagée, écritures sérialisées.
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._lock = threading.RLock()
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)

    # ------------------------------------------------------------------ création
    @classmethod
    def from_seed(cls, seed_path: str | Path, db_path: str | Path = ":memory:") -> "OrderStore":
        """Crée une base (vide) et la remplit depuis le fichier JSON de démonstration."""
        store = cls(db_path)
        if store.count_orders() > 0:
            raise ValueError(f"La base {db_path} contient déjà des commandes ; utilisez `reset_from_seed`.")
        store._load_seed(seed_path)
        return store

    @classmethod
    def open(cls, seed_path: str | Path, db_path: str | Path) -> "OrderStore":
        """Base conservée entre les appels : remplie au premier usage, jamais écrasée ensuite."""
        store = cls(db_path)
        if store.count_orders() == 0:
            store._load_seed(seed_path)
        return store

    def reset_from_seed(self, seed_path: str | Path) -> None:
        """Remet la base de démonstration dans son état initial (journal d'audit compris)."""
        with self._conn:
            for table in ("identity_failures", "audit_log", "order_items", "orders", "customers"):
                self._conn.execute(f"DELETE FROM {table}")
        self._load_seed(seed_path)

    def _load_seed(self, seed_path: str | Path) -> None:
        data = json.loads(Path(seed_path).read_text(encoding="utf-8"))
        with self._conn:
            self._conn.executemany(
                "INSERT INTO customers VALUES (:customer_id, :first_name, :last_name, :postal_code, :city)",
                data["customers"],
            )
            for o in data["orders"]:
                OrderStatus(o["status"])  # valide le statut
                self._conn.execute(
                    "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)",
                    (o["order_id"], o["customer_id"], o["status"], o["created_at"],
                     o["delivery_address"], o["delivery_slot"]),
                )
                self._conn.executemany(
                    "INSERT INTO order_items VALUES (?, ?, ?, ?, ?)",
                    [(o["order_id"], i["item_no"], i["product"], i["unit_price_cents"], i["quantity"])
                     for i in o["items"]],
                )

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------ lecture
    def count_orders(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]

    def get_customer(self, customer_id: str) -> Customer | None:
        row = self._conn.execute("SELECT * FROM customers WHERE customer_id = ?", (customer_id,)).fetchone()
        return Customer(**dict(row)) if row else None

    def get_order(self, order_id: int) -> Order | None:
        row = self._conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id,)).fetchone()
        if row is None:
            return None
        items = self._conn.execute(
            "SELECT item_no, product, unit_price_cents, quantity FROM order_items "
            "WHERE order_id = ? ORDER BY item_no", (order_id,),
        ).fetchall()
        return Order(
            order_id=row["order_id"],
            customer_id=row["customer_id"],
            status=OrderStatus(row["status"]),
            created_at=row["created_at"],
            delivery_address=row["delivery_address"],
            delivery_slot=row["delivery_slot"],
            items=tuple(OrderItem(**dict(i)) for i in items),
        )

    def orders_of_customer(self, customer_id: str) -> list[int]:
        rows = self._conn.execute(
            "SELECT order_id FROM orders WHERE customer_id = ? ORDER BY order_id", (customer_id,)
        ).fetchall()
        return [r[0] for r in rows]

    def audit_entries(self, session_id: str | None = None) -> list[dict]:
        """Écritures d'un appel, ou toutes."""
        rows = self._conn.execute("SELECT * FROM audit_log WHERE ?1 IS NULL OR session_id = ?1 ORDER BY id",
                                  (session_id,)).fetchall()
        return [
            {**dict(r), "before": json.loads(r["before_json"]), "after": json.loads(r["after_json"])}
            for r in rows
        ]

    # ------------------------------------------------------------------ échecs d'identité
    def record_identity_failure(self, order_id: int, now: float | None = None) -> None:
        """Numéro et heure seulement, que la commande existe ou non : ni nom ni code postal."""
        now = time.time() if now is None else now
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM identity_failures WHERE at < ?", (now - ORDER_LOCK_SECONDS,))
            self._conn.execute("INSERT INTO identity_failures VALUES (?, ?)", (order_id, now))

    def identity_locked(self, order_id: int, now: float | None = None) -> bool:
        since = (time.time() if now is None else now) - ORDER_LOCK_SECONDS
        n = self._conn.execute("SELECT COUNT(*) FROM identity_failures WHERE order_id = ? AND at >= ?",
                               (order_id, since)).fetchone()[0]
        return n >= ORDER_LOCK_FAILURES

    def clear_identity_failures(self, order_id: int) -> None:
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM identity_failures WHERE order_id = ?", (order_id,))

    # ------------------------------------------------------------------ écriture
    def apply(self, action: OrderAction, approval: Approval) -> Order:
        """Exécute une action approuvée. Revérifie tout avant d'écrire (défense en profondeur)."""
        with self._lock:
            return self._apply_locked(action, approval)

    def _apply_locked(self, action: OrderAction, approval: Approval) -> Order:
        if approval.action != action:
            raise UnauthorizedWriteError("L'approbation ne correspond pas à l'action demandée.")
        missing = REQUIRED_CHECKS - approval.checks
        if missing:
            raise UnauthorizedWriteError(f"Contrôles manquants : {sorted(c.value for c in missing)}")

        before = self.get_order(action.order_id)
        if before is None:
            raise UnauthorizedWriteError(f"Commande inconnue : {action.order_id}")
        if before.customer_id != approval.customer_id:
            raise UnauthorizedWriteError("La commande n'appartient pas au client approuvé.")
        rule = check_transition(before.status, action.action_type)
        if not rule.allowed:
            raise UnauthorizedWriteError(f"Transition interdite ({before.status.value} → {action.action_type.value}).")

        with self._conn:  # transaction : écriture + audit, ou rien
            # Écriture CONDITIONNELLE : seulement si le statut est encore celui qui a été vérifié. Deux appels qui
            # annulent la même commande au même instant : SQLite sérialise les écritures, le second ne modifie rien.
            changed = self._conn.execute("UPDATE orders SET status = status WHERE order_id = ? AND status = ?",
                                         (action.order_id, before.status.value)).rowcount
            if changed != 1:
                raise ConcurrentChangeError(f"La commande {action.order_id} a changé pendant la demande.")
            self._write(action, before)
            after = self.get_order(action.order_id)
            self._conn.execute(
                "INSERT INTO audit_log (timestamp, session_id, turn, model_name, order_id, action, "
                "before_json, after_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (datetime.now(timezone.utc).isoformat(timespec="milliseconds"), approval.session_id,
                 approval.turn, approval.model_name, action.order_id, action.action_type.value,
                 json.dumps(before.to_public_dict(), ensure_ascii=False),
                 json.dumps(after.to_public_dict(), ensure_ascii=False)),
            )
        return after

    def _write(self, action: OrderAction, before: Order) -> None:
        new_status = resulting_status(action.action_type)
        if new_status is not None:
            changed = self._conn.execute("UPDATE orders SET status = ? WHERE order_id = ? AND status = ?",
                                         (new_status.value, action.order_id, before.status.value)).rowcount
            if changed != 1:
                raise ConcurrentChangeError(f"La commande {action.order_id} a changé pendant la demande.")
        elif action.action_type is ActionType.MODIFY_ADDRESS:
            self._conn.execute("UPDATE orders SET delivery_address = ? WHERE order_id = ?",
                               (action.new_value, action.order_id))
        elif action.action_type is ActionType.MODIFY_SLOT:
            self._conn.execute("UPDATE orders SET delivery_slot = ? WHERE order_id = ?",
                               (action.new_value, action.order_id))
        elif action.action_type is ActionType.MODIFY_QUANTITY:
            if action.item_no not in {i.item_no for i in before.items}:
                raise UnauthorizedWriteError(f"Article {action.item_no} absent de la commande.")
            if not (action.new_value or "").isdigit() or not (
                MIN_QUANTITY <= int(action.new_value) <= MAX_QUANTITY
            ):
                raise UnauthorizedWriteError(f"Quantité invalide : {action.new_value!r}")
            self._conn.execute(
                "UPDATE order_items SET quantity = ? WHERE order_id = ? AND item_no = ?",
                (int(action.new_value), action.order_id, action.item_no),
            )
        else:  # pragma: no cover - toutes les actions sont couvertes ci-dessus
            raise UnauthorizedWriteError(f"Action non gérée : {action.action_type}")
