import json

import pytest

from tests.conftest import FAQ_PATH, SEED
from voice_secretary.orders.faq import FAQ
from voice_secretary.orders.models import OrderStatus
from voice_secretary.orders.rules import check_transition
from voice_secretary.orders.actions import ActionType
from voice_secretary.orders.store import OrderStore
from voice_secretary.text.normalize import fold


def test_seed_loaded(store):
    data = json.loads(SEED.read_text(encoding="utf-8"))
    assert store.count_orders() == len(data["orders"]) == 60
    statuses = {store.get_order(o["order_id"]).status for o in data["orders"]}
    assert statuses == set(OrderStatus)
    order = store.get_order(1042)
    assert order.customer_id == "C001" and order.total_cents == 7900
    assert store.get_customer("C001").full_name == "Sara Benali"
    assert 1042 in store.orders_of_customer("C001")
    assert store.get_order(424242) is None


def test_seed_is_reproducible():
    import importlib.util
    spec = importlib.util.spec_from_file_location("gen", SEED.parents[2] / "tools" / "generate_orders_seed.py")
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    assert gen.build() == json.loads(SEED.read_text(encoding="utf-8"))


def test_file_db_and_reset(tmp_path):
    db = tmp_path / "orders.sqlite"
    store = OrderStore.from_seed(SEED, db)
    store._conn.execute("UPDATE orders SET status='annulee' WHERE order_id=1042")
    store._conn.commit()
    store.close()
    with pytest.raises(ValueError):
        OrderStore.from_seed(SEED, db)
    store = OrderStore(db)
    store.reset_from_seed(SEED)
    assert store.get_order(1042).status is OrderStatus.EN_ATTENTE
    store.close()


@pytest.mark.parametrize("status,action,allowed", [
    (OrderStatus.EN_ATTENTE, ActionType.MODIFY_QUANTITY, True),
    (OrderStatus.CONFIRMEE, ActionType.CANCEL, True),
    (OrderStatus.CONFIRMEE, ActionType.MODIFY_SLOT, True),
    (OrderStatus.CONFIRMEE, ActionType.MODIFY_QUANTITY, False),
    (OrderStatus.EXPEDIEE, ActionType.MODIFY_ADDRESS, False),
    (OrderStatus.LIVREE, ActionType.CANCEL, False),
    (OrderStatus.ANNULEE, ActionType.CONFIRM, False),
])
def test_transition_matrix(status, action, allowed):
    assert check_transition(status, action).allowed is allowed


def test_faq_lookup():
    faq = FAQ.from_json(FAQ_PATH)
    assert faq.answer("je veux être remboursé").entry_id == "remboursement"
    assert faq.answer("quels moyens de paiement ?").entry_id == "paiement"
    assert faq.answer("") is None


def test_fold():
    assert fold("  Élodie  LEFÈVRE-d'Arc ") == "elodie lefevre d arc"
