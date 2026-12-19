"""Journal d'événements structuré au format JSONL (équivalent robuste du `assistant.log` de la référence, §1.6).

Une ligne = un événement JSON. `log_viewer` relit ce fichier
sans jamais modifier le fonctionnement de l'agent.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Iterator

# Types d'événements reconnus. Une liste fermée évite les fautes de frappe silencieuses.
EVENT_TYPES = frozenset({
    "session_start",
    "user_audio",        # métadonnées de l'audio reçu (durée, fréquence)
    "stt_result",        # transcription + latence
    "nlu_result",        # proposition du modèle (intention, slots, sortie brute)
    "policy_decision",   # décision de Python : autorisé / refusé / confirmation demandée
    "order_action",      # écriture effectuée sur une commande (avant / après)
    "assistant_reply",   # texte de la réponse
    "tts_result",        # synthèse + latence
    "error",
    "session_end",
})


def _to_jsonable(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return _to_jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(_to_jsonable(k)): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item") and callable(value.item):  # scalaires numpy
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    return value


class SessionLogger:
    """Écrit les événements d'une session dans un fichier JSONL (ajout, ligne par ligne)."""

    def __init__(self, path: str | Path, session_id: str) -> None:
        self.path = Path(path)
        self.session_id = session_id
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(self, event_type: str, turn: int | None = None, **data: Any) -> dict[str, Any]:
        if event_type not in EVENT_TYPES:
            raise ValueError(f"Type d'événement inconnu : {event_type!r}")
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "session_id": self.session_id,
            "turn": turn,
            "event": event_type,
            "data": _to_jsonable(data),
        }
        line = json.dumps(event, ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        return event


    def redact(self, private: dict[str, str]) -> None:
        """Réécrit le journal sans les valeurs personnelles : {valeur: étiquette}. Le diagnostic (décisions, durées) reste."""
        rules = [(re.compile(_spaced(v) if v.isdigit() else rf"(?<!\w){re.escape(v)}(?!\w)", re.I), label)
                 for v, label in sorted(private.items(), key=lambda kv: -len(kv[0])) if len(v) >= 2]
        if not rules or not self.path.is_file():
            return

        def clean(value: Any) -> Any:
            if isinstance(value, str):
                for pattern, label in rules:
                    value = pattern.sub(label, value)
                return value
            if isinstance(value, dict):
                return {k: clean(v) for k, v in value.items()}
            return [clean(v) for v in value] if isinstance(value, list) else value

        with self._lock:
            lines = [json.dumps({**e, "data": clean(e.get("data", {}))}, ensure_ascii=False) for e in read_events(self.path)]
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
            temporary.replace(self.path)


def _spaced(digits: str) -> str:
    """« 20250 » tel quel ou dicté « 2 0 2 5 0 », « 20 250 », « 2-0-2-5-0 »."""
    return r"(?<!\d)" + r"[ .,-]*".join(digits) + r"(?!\d)"


@dataclass(frozen=True)
class LogPolicy:
    """Section `logging` de configs/config.yaml : ce que les journaux gardent, et combien de temps."""

    keep_days: int = 30
    redact: bool = True

    @classmethod
    def from_config(cls, config: Any) -> "LogPolicy":
        raw = (getattr(config, "raw", None) or {}).get("logging") or {}
        return cls(int(raw.get("keep_days", cls.keep_days)), bool(raw.get("redact", cls.redact)))


def purge_logs(logs_dir: str | Path, keep_days: int) -> int:
    """Supprime les journaux d'appel plus vieux que `keep_days` jours ; 0 : ne supprime rien."""
    if keep_days <= 0:
        return 0
    limit, removed = time.time() - keep_days * 86400, 0
    for path in Path(logs_dir).glob("session_*.jsonl"):
        if path.stat().st_mtime < limit:
            path.unlink()
            removed += 1
    return removed


def read_events(path: str | Path, skip_invalid: bool = True) -> Iterator[dict[str, Any]]:
    """Relit un journal JSONL. Une ligne corrompue (ex. écriture interrompue) est ignorée par défaut."""
    path = Path(path)
    if not path.is_file():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                if not skip_invalid:
                    raise
