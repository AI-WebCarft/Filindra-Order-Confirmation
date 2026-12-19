"""État du PC et des modèles : ce dont la page a besoin, et rien d'autre.

Le journal des appels, la comparaison et les résultats d'évaluation sont des outils internes en ligne de commande
(tools/journal.py, evaluation/) : ils ne sont pas servis au client.
"""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, Request

from api.sessions import calls_of
from voice_secretary import registry
from voice_secretary.opening_hours import advisors_open
from voice_secretary.resources import process_rss_gb

router = APIRouter(prefix="/api")


def configurations(config) -> dict[str, dict[str, str]]:
    """Les DEUX configurations du projet. Seule la transcription change ; compréhension et voix sont identiques."""
    return {spec.family: {"stt": spec.name, "nlu": config.nlu_model, "tts": config.tts_model}
            for spec in registry.list_models("stt")}


@router.get("/status")
def status(request: Request):
    calls = calls_of(request)
    service = calls.service
    cfg, margin = service.config, service.settings.ram_margin_gb
    choices = {family: {**names, "available": registry.is_available("stt", names["stt"]),
                        "required_gb": round(registry.get_spec("stt", names["stt"]).ram_gb + margin, 2)}
               for family, names in configurations(cfg).items()}
    return {
        "ram_free_gb": round(service._available(), 2),
        "app_gb": round(process_rss_gb(), 2),
        "loaded": [{"kind": kind, "name": name} for kind, name in service.loaded()],
        "default": registry.get_spec("stt", cfg.stt_model).family,
        "configurations": choices,
        "limits": {"audio_seconds": service.audio_limits.max_seconds, "audio_bytes": service.audio_limits.max_bytes},
        "advisors_open": advisors_open(datetime.now()),
        "log_days": service.logs.keep_days,
        "calls": calls.count(),
    }


@router.post("/models/release")
async def release(request: Request):
    calls = calls_of(request)
    await calls.run(calls.service.release_all)
    return {"ram_free_gb": round(calls.service._available(), 2), "loaded": []}
