"""État du PC et des modèles, journal des conversations, comparaison et résultats d'évaluation."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field, StringConstraints

from api.calls import ApiError
from api.sessions import calls_of, check_model
from voice_secretary import registry
from voice_secretary.config import PROJECT_ROOT
from voice_secretary.evaluation import reports
from voice_secretary.log_viewer import (
    TABLE_HEADERS,
    conversation_messages,
    list_sessions,
    load_session,
    summarize,
    turns_table,
)
from voice_secretary.resources import process_rss_gb

router = APIRouter(prefix="/api")
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"
KINDS = ("stt", "nlu", "tts")


class Comparison(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
    models: Annotated[list[str], Field(min_length=1, max_length=4)]


def _presets(models: dict[str, list[dict]], defaults: dict[str, str]) -> dict[str, dict]:
    """Choix groupés. `substituted` : étapes où aucun modèle de cette famille n'est prêt (dit à l'utilisateur)."""
    out = {"recommended": {**defaults, "substituted": []}}
    for family in ("scratch", "pretrained"):
        preset: dict = {"substituted": []}
        for kind in KINDS:
            names = [m["name"] for m in models[kind] if m["family"] == family and m["available"]]
            if defaults[kind] in names:
                preset[kind] = defaults[kind]
            elif names:
                preset[kind] = names[0]
            else:
                preset[kind] = defaults[kind]
                preset["substituted"].append(kind)
        out[family] = preset
    return out


@router.get("/status")
def status(request: Request):
    calls = calls_of(request)
    service = calls.service
    cfg, settings = service.config, service.settings
    models = {kind: [{"name": s.name, "family": s.family, "description": s.description, "step": s.step,
                      "available": registry.is_available(kind, s.name),
                      "required_gb": round(s.ram_gb + settings.ram_margin_gb, 2)}
                     for s in registry.list_models(kind)] for kind in KINDS}
    defaults = {"stt": cfg.stt_model, "nlu": cfg.nlu_model, "tts": cfg.tts_model}
    return {
        "ram_free_gb": round(service._available(), 2),
        "app_gb": round(process_rss_gb(), 2),
        "loaded": [{"kind": kind, "name": name} for kind, name in service.loaded()],
        "models": models,
        "defaults": defaults,
        "presets": _presets(models, defaults),
        "limits": {"audio_seconds": service.audio_limits.max_seconds, "audio_bytes": service.audio_limits.max_bytes},
        "calls": calls.count(),
    }


@router.post("/models/release")
async def release(request: Request):
    calls = calls_of(request)
    await calls.run(calls.service.release_all)
    return {"ram_free_gb": round(calls.service._available(), 2), "loaded": []}


@router.get("/journal")
def journal(request: Request, limit: int = 50):
    files = list_sessions(calls_of(request).service.config.logs_dir)[:max(1, min(limit, 200))]
    return [{"id": p.stem.removeprefix("session_"),
             "modified": datetime.fromtimestamp(p.stat().st_mtime).astimezone().isoformat(timespec="seconds")}
            for p in files]


@router.get("/journal/{session_id}")
def journal_session(session_id: str, request: Request, details: bool = True):
    # L'identifiant est cherché dans la liste des journaux, jamais utilisé pour construire un chemin.
    files = {p.stem.removeprefix("session_"): p for p in list_sessions(calls_of(request).service.config.logs_dir)}
    if session_id not in files:
        raise ApiError(404, "journal", "Conversation introuvable dans le journal.")
    session = load_session(files[session_id])
    return {"summary": summarize(session), "messages": conversation_messages(session, details),
            "table": {"headers": TABLE_HEADERS, "rows": turns_table(session)}, "events": session.raw_events[-200:]}


@router.post("/compare")
async def compare(body: Comparison, request: Request):
    calls = calls_of(request)
    names = list(dict.fromkeys(check_model("nlu", n) for n in body.models))
    return {"rows": await calls.run(lambda: calls.service.compare_nlu(body.text, names))}


@router.get("/results")
def results():
    return {"nlu": {"headers": reports.NLU_HEADERS, "rows": reports.nlu_table(RESULTS_DIR)},
            "e2e": {"headers": reports.E2E_HEADERS, "rows": reports.e2e_table(RESULTS_DIR)},
            "stt": {"headers": reports.STT_HEADERS, "rows": reports.stt_table(RESULTS_DIR)}}
