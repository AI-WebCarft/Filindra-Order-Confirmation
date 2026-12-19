"""Étapes d'un tour, envoyées au navigateur au moment où le service les journalise.

Le service écrit déjà chaque étape dans le journal JSONL. `ObservedLogger` écrit la même chose, au même endroit,
et prévient en plus un observateur : aucune modification du service, aucune étape inventée.
"""

from __future__ import annotations

from typing import Any, Callable

from voice_secretary.logging_utils import SessionLogger

Emit = Callable[[dict[str, Any]], None]


class ObservedLogger(SessionLogger):
    listener: Callable[[str, dict[str, Any]], None] | None = None

    def log(self, event_type: str, turn: int | None = None, **data: Any) -> dict[str, Any]:
        event = super().log(event_type, turn, **data)
        if self.listener is not None:
            self.listener(event_type, event["data"])
        return event


def stage(name: str, kind: str, model: str, loaded: list[tuple[str, str]]) -> dict[str, Any]:
    """`loading` : le modèle n'est pas encore en mémoire, l'étape sera plus longue."""
    return {"type": "stage", "stage": name, "model": model, "loading": (kind, model) not in loaded}


def translate(event: str, data: dict[str, Any], selection, loaded: list[tuple[str, str]]) -> list[dict[str, Any]]:
    """Événement du journal → messages pour l'interface."""
    if event == "user_audio":
        return [stage("transcribing", "stt", selection.stt, loaded)]
    if event == "stt_result":
        return [{"type": "transcript", "text": data["normalized_text"], "raw": data["text"], "model": data["model"],
                 "rejected": data.get("rejected")},
                stage("understanding", "nlu", selection.nlu, loaded)]
    if event == "nlu_result":
        result = data.get("result") or {}
        return [{"type": "proposal", "model": data["model"], "intent": result.get("intent"),
                 "slots": result.get("slots", {}), "error": data.get("error")}]
    if event == "policy_decision":
        decision = data["decision"]
        return [{"type": "decision", "kind": decision["kind"], "data": decision["data"],
                 "identity_verified_now": decision["identity_verified_now"],
                 "pending_abandoned": decision["pending_abandoned"]}]
    if event == "assistant_reply":
        return [{"type": "reply", "text": data["text"]}, stage("speaking", "tts", selection.tts, loaded)]
    return []
