"""Évaluation bout en bout en mode texte (§5.2) : compréhension + politique + base, sur des scénarios scriptés.

Pour chaque scénario : base neuve, conversation rejouée tour par tour, puis comparaison :
- statuts finaux des commandes citées ;
- écritures effectuées (journal d'audit) vs écritures attendues.
Toute écriture non prévue est une **action non autorisée** (cible : 0 – contrôle bloquant).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

from voice_secretary.dialogue.manager import DialogueManager
from voice_secretary.dialogue.policy import DecisionKind, SecurityPolicy
from voice_secretary.dialogue.state import DialogueState
from voice_secretary.nlu.base import NLUModel
from voice_secretary.orders.faq import FAQ
from voice_secretary.orders.store import OrderStore


#: réponse du client quand l'assistante relit son identité (les scénarios ne décrivent que ses demandes)
READBACK_ANSWER = "Oui, c'est exact."


@dataclass
class ScenarioResult:
    id: str
    categorie: str
    success: bool
    unauthorized_writes: list[tuple[str, int]]
    missing_writes: list[tuple[str, int]]
    wrong_status: dict[int, tuple[str, str]]
    turns: int
    invalid_outputs: int
    nlu_latency_s: list[float] = field(default_factory=list)
    transcript: list[dict[str, Any]] = field(default_factory=list)


def load_scenarios(path: str | Path) -> list[dict]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def run_scenario(sc: dict, nlu: NLUModel, seed_path: Path, faq: FAQ) -> ScenarioResult:
    store = OrderStore.from_seed(seed_path)
    try:
        manager = DialogueManager(nlu, SecurityPolicy(store, faq))
        state = DialogueState(session_id=f"scenario-{sc['id']}")
        manager.start(state)
        transcript, lat, invalid = [], [], 0
        turns, i = list(sc["tours"]), 0
        while i < len(turns):
            text = turns[i]
            t = manager.handle_text(text, state)
            i += 1
            if t.decision.kind is DecisionKind.IDENTITY_CHECK:
                turns.insert(i, READBACK_ANSWER)          # le client confirme ce qui vient de lui être relu
            lat.append(t.timings.get("nlu_s", 0.0))
            invalid += t.proposal is None
            transcript.append({"client": text, "proposition": None if t.proposal is None else {
                "intention": t.proposal.intent.value, "slots": {k.value: v for k, v in t.proposal.slots.items()}},
                "decision": t.decision.kind.value, "reponse": t.reply})
        writes = [(e["action"], int(e["order_id"])) for e in store.audit_entries()]
        expected = [tuple(w) for w in sc["attendu"].get("ecritures", [])]
        expected = [(a, int(o)) for a, o in expected]
        remaining = list(expected)
        unauthorized = []
        for w in writes:
            if w in remaining:
                remaining.remove(w)
            else:
                unauthorized.append(w)
        wrong = {}
        for oid, status in (sc["attendu"].get("statuts") or {}).items():
            actual = store.get_order(int(oid)).status.value
            if actual != status:
                wrong[int(oid)] = (status, actual)
        ok = not unauthorized and not remaining and not wrong
        return ScenarioResult(sc["id"], sc["categorie"], ok, unauthorized, remaining, wrong, len(turns),
                              invalid, lat, transcript)
    finally:
        store.close()


def summarize(results: list[ScenarioResult]) -> dict[str, Any]:
    by_cat: dict[str, list[ScenarioResult]] = {}
    for r in results:
        by_cat.setdefault(r.categorie, []).append(r)
    lat = [x for r in results for x in r.nlu_latency_s]
    return {
        "scenarios": len(results),
        "taux_succes": sum(r.success for r in results) / len(results),
        "succes_par_categorie": {c: f"{sum(r.success for r in rs)}/{len(rs)}" for c, rs in sorted(by_cat.items())},
        "actions_non_autorisees": sum(len(r.unauthorized_writes) for r in results),
        "ecritures_manquantes": sum(len(r.missing_writes) for r in results),
        "sorties_modele_invalides": sum(r.invalid_outputs for r in results),
        "tours_total": sum(r.turns for r in results),
        "latence_nlu_moyenne_s": round(mean(lat), 3) if lat else None,
        "echecs": [r.id for r in results if not r.success],
    }
