"""Modèles de données des commandes fictives."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class OrderStatus(str, Enum):
    EN_ATTENTE = "en_attente"
    CONFIRMEE = "confirmee"
    EXPEDIEE = "expediee"
    LIVREE = "livree"
    ANNULEE = "annulee"


#: créneaux de livraison autorisés (clé normalisée → libellé lu au client)
DELIVERY_SLOTS: dict[str, str] = {
    "matin": "le matin, de 8 h à 12 h",
    "apres-midi": "l'après-midi, de 12 h à 18 h",
    "soiree": "en soirée, de 18 h à 21 h",
}

MIN_QUANTITY = 1
MAX_QUANTITY = 10


@dataclass(frozen=True)
class Customer:
    customer_id: str
    first_name: str
    last_name: str
    postal_code: str
    city: str

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.last_name}"


@dataclass(frozen=True)
class OrderItem:
    item_no: int
    product: str
    unit_price_cents: int
    quantity: int

    @property
    def total_cents(self) -> int:
        return self.unit_price_cents * self.quantity


@dataclass(frozen=True)
class Order:
    order_id: int
    customer_id: str
    status: OrderStatus
    created_at: str
    delivery_address: str
    delivery_slot: str
    items: tuple[OrderItem, ...]

    @property
    def total_cents(self) -> int:
        return sum(i.total_cents for i in self.items)

    def to_public_dict(self) -> dict:
        """Informations lisibles par le client vérifié (jamais d'autres clients)."""
        return {
            "order_id": self.order_id,
            "status": self.status.value,
            "created_at": self.created_at,
            "delivery_address": self.delivery_address,
            "delivery_slot": self.delivery_slot,
            "items": [
                {"item_no": i.item_no, "product": i.product, "quantity": i.quantity,
                 "unit_price_cents": i.unit_price_cents}
                for i in self.items
            ],
            "total_cents": self.total_cents,
        }
