"""Lecture et synthèse des journaux JSONL de sessions (étape 4).

Équivalent structuré du « Conversation Viewer » du projet de référence (§1.4 c) :
le visualiseur LIT les journaux et ne modifie jamais le fonctionnement de l'agent.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from voice_secretary.logging_utils import read_events


@dataclass
class TurnView:
    turn: int
    client_text: str | None = None
    stt: dict[str, Any] | None = None           # modèle, texte brut, texte normalisé, latence
    proposal: dict[str, Any] | None = None      # modèle, intention, slots, erreur, latence
    decision: dict[str, Any] | None = None      # type + données de la politique
    action: dict[str, Any] | None = None        # écriture effectuée (avant / après)
    reply: str | None = None
    reply_reference: str | None = None
    reply_mode: str | None = None
    tts: dict[str, Any] | None = None
    errors: list[dict[str, Any]] = field(default_factory=list)
    latencies: dict[str, float] = field(default_factory=dict)


@dataclass
class SessionView:
    session_id: str
    path: Path
    started_at: str | None
    nlu_model: str | None
    reply_mode: str | None
    turns: list[TurnView]
    raw_events: list[dict[str, Any]]


def list_sessions(logs_dir: str | Path) -> list[Path]:
    """Fichiers de session, du plus récent au plus ancien."""
    files = Path(logs_dir).glob("session_*.jsonl")
    return sorted(files, key=lambda p: p.stat().st_mtime, reverse=True)


def load_session(path: str | Path) -> SessionView:
    path = Path(path)
    events = list(read_events(path))
    turns: dict[int, TurnView] = {}

    def get(n: int | None) -> TurnView:
        n = n or 0
        if n not in turns:
            turns[n] = TurnView(turn=n)
        return turns[n]

    session_id, started_at, nlu_model, reply_mode = path.stem.removeprefix("session_"), None, None, None
    for e in events:
        kind, data, t = e.get("event"), e.get("data", {}), get(e.get("turn"))
        session_id = e.get("session_id", session_id)
        if kind == "session_start":
            started_at = e.get("timestamp")
            nlu_model, reply_mode = data.get("nlu"), data.get("reply_mode")
        elif kind == "stt_result":
            t.stt = {"modele": data.get("model"), "texte": data.get("text"),
                     "texte_normalise": data.get("normalized_text", data.get("text"))}
            t.latencies["stt_s"] = data.get("latency_s", 0.0)
        elif kind == "nlu_result":
            t.client_text = data.get("text")
            result = data.get("result") or {}
            t.proposal = {"modele": data.get("model"), "intention": result.get("intent"),
                          "slots": result.get("slots", {}), "erreur": data.get("error"),
                          "sortie_brute": result.get("raw_output")}
            t.latencies["nlu_s"] = data.get("latency_s", 0.0)
        elif kind == "policy_decision":
            d = data.get("decision") or {}
            t.decision = {"type": d.get("kind"), **(d.get("data") or {}),
                          "identite_verifiee_a_ce_tour": d.get("identity_verified_now", False),
                          "action_precedente_abandonnee": d.get("pending_abandoned", False)}
        elif kind == "order_action":
            t.action = data
        elif kind == "assistant_reply":
            t.reply, t.reply_reference, t.reply_mode = data.get("text"), data.get("reference"), data.get("mode")
        elif kind == "tts_result":
            t.tts = {"modele": data.get("model"), "duree_audio_s": data.get("audio_duration_s")}
            t.latencies["tts_s"] = data.get("latency_s", 0.0)
        elif kind == "error":
            t.errors.append(data)
    return SessionView(session_id, path, started_at, nlu_model, reply_mode,
                       [turns[k] for k in sorted(turns)], events)


# Au-delà, une latence vient presque toujours d'une mise en veille du PC ou d'un manque de RAM
# (cas observé : 3 h « de TTS » pendant une veille). Exclue des moyennes, signalée à part.
OUTLIER_LATENCY_S = 600.0


def summarize(session: SessionView) -> dict[str, Any]:
    client_turns = [t for t in session.turns if t.client_text is not None]
    decisions = Counter(t.decision["type"] for t in client_turns if t.decision)
    intents = Counter(t.proposal["intention"] for t in client_turns
                      if t.proposal and t.proposal.get("intention"))
    lat: dict[str, list[float]] = defaultdict(list)
    outliers = 0
    for t in session.turns:
        for k, v in t.latencies.items():
            if v is None:
                continue
            if v > OUTLIER_LATENCY_S:
                outliers += 1
                continue
            lat[k].append(v)
    return {
        "session": session.session_id,
        "debut": session.started_at,
        "modele_comprehension": session.nlu_model,
        "mode_reponse": session.reply_mode,
        "tours_client": len(client_turns),
        "evenements": len(session.raw_events),
        "sorties_modele_invalides": sum(1 for t in client_turns if t.proposal and t.proposal.get("erreur")),
        "intentions": dict(intents),
        "decisions": dict(decisions),
        "actions_executees": sum(1 for t in session.turns if t.action),
        "refus": decisions.get("refus", 0),
        "latence_moyenne_s": {k: round(mean(v), 2) for k, v in sorted(lat.items()) if v},
        "latences_aberrantes_exclues": outliers,
        "erreurs": sum(len(t.errors) for t in session.turns),
    }


def conversation_messages(session: SessionView, show_details: bool = False) -> list[dict[str, str]]:
    """Messages au format gr.Chatbot. Avec `show_details`, ajoute pour chaque tour ce que le
    modèle a proposé et ce que Python a décidé (le cœur de l'architecture « propose / décide »)."""
    messages: list[dict[str, str]] = []
    for t in session.turns:
        if t.client_text is not None:
            content = t.client_text
            if show_details and t.stt and t.stt["texte"] != t.client_text:
                content += f"\n\n_(STT brut : « {t.stt['texte']} »)_"
            messages.append({"role": "user", "content": content})
        if show_details and t.proposal is not None:
            p = t.proposal
            proposed = (f"⚠️ sortie du modèle invalide : {p['erreur']}" if p.get("erreur")
                        else f"modèle **{p['modele']}** propose `{p['intention']}` {p['slots'] or ''}")
            decided = f"Python décide **{t.decision['type']}**" if t.decision else ""
            lat = ", ".join(f"{k.removesuffix('_s')} {v:.1f} s" for k, v in t.latencies.items())
            action = ""
            if t.action:
                action = f"\n✅ écriture : {t.action.get('action')} sur la commande {t.action.get('order_id')}"
            messages.append({"role": "assistant", "content": f"🔎 {proposed}\n→ {decided}{action}\n⏱ {lat}"})
        if t.reply:
            messages.append({"role": "assistant", "content": t.reply})
    return messages


def turns_table(session: SessionView) -> list[list[Any]]:
    """Lignes pour un tableau : tour, client, intention, décision, action, latences."""
    rows = []
    for t in session.turns:
        if t.client_text is None:
            continue
        p = t.proposal or {}
        rows.append([
            t.turn,
            t.client_text,
            p.get("intention") or f"ERREUR ({p.get('erreur')})",
            ", ".join(f"{k}={v}" for k, v in (p.get("slots") or {}).items()),
            (t.decision or {}).get("type"),
            f"{t.action.get('action')} #{t.action.get('order_id')}" if t.action else "",
            round(t.latencies.get("stt_s", 0.0), 2) if "stt_s" in t.latencies else None,
            round(t.latencies.get("nlu_s", 0.0), 2),
            round(t.latencies.get("tts_s", 0.0), 2) if "tts_s" in t.latencies else None,
        ])
    return rows


TABLE_HEADERS = ["tour", "client", "intention", "slots", "décision", "écriture", "STT (s)", "NLU (s)", "TTS (s)"]
