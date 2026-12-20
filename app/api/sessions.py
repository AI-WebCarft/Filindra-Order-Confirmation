"""Conversation : ouvrir un appel, envoyer du texte ou de la voix, écouter la réponse, raccrocher."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, StringConstraints

from api.calls import ApiError, CallManager
from voice_secretary import registry
from voice_secretary.service import Selection

router = APIRouter(prefix="/api/sessions")


class Models(BaseModel):
    """Transcription choisie : le modèle entraîné de zéro ou le modèle préentraîné de référence.

    La compréhension et la voix sont les mêmes pour les deux (configs/config.yaml) : la comparaison reste équitable."""

    model_config = ConfigDict(extra="forbid")
    model: Literal["scratch", "pretrained"] | None = None


class Start(Models):
    voice: bool = False          # appel parlé : le STT est préparé pendant le message d'accueil


class Message(BaseModel):
    heard: bool = True           # la dernière question a été lue ou entendue jusqu'au bout
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


def calls_of(request: Request) -> CallManager:
    return request.app.state.calls


def selection_of(models: Models, calls: CallManager) -> Selection:
    cfg = calls.service.config
    stt = next(s.name for s in registry.list_models("stt") if s.family == models.model) if models.model else cfg.stt_model
    return Selection(stt=stt, nlu=cfg.nlu_model, tts=cfg.tts_model)


def stream(lines) -> StreamingResponse:
    return StreamingResponse(lines, media_type="application/x-ndjson")


@router.post("")
async def start(models: Start, request: Request):
    calls = calls_of(request)
    return stream(calls.start(selection_of(models, calls), models.voice))


@router.get("/{call_id}")
async def state(call_id: str, request: Request):
    """Dernier état connu : permet à l'interface de se resynchroniser après une coupure."""
    call = calls_of(request).get(call_id)
    return {"id": call.id, "busy": call.busy, "view": call.view}


@router.put("/{call_id}/models")
async def choose_models(call_id: str, models: Models, request: Request):
    """Change les modèles pour les tours suivants, sans interrompre la conversation."""
    calls = calls_of(request)
    call = calls.get(call_id)
    if call.busy:
        raise ApiError(409, "busy", "Attendez la fin du message en cours.")
    call.selection = selection_of(models, calls)
    return vars(call.selection)


@router.post("/{call_id}/text")
async def text(call_id: str, message: Message, request: Request):
    calls = calls_of(request)
    return stream(calls.text(calls.get(call_id), message.text, message.heard))


@router.post("/{call_id}/silence")
async def silence(call_id: str, request: Request):
    """Aucune parole depuis un moment : relance du client."""
    calls = calls_of(request)
    return stream(calls.silence(calls.get(call_id)))


@router.post("/{call_id}/audio")
async def audio(call_id: str, request: Request, heard: bool = False):
    """Corps brut (WAV, FLAC, OGG ou MP3). La taille est contrôlée pendant la réception.

    `heard=true` seulement si la réponse précédente a été jouée en entier avant que la personne ne parle."""
    calls = calls_of(request)
    call = calls.get(call_id)
    limit, data = calls.service.audio_limits.max_bytes, bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > limit:
            raise ApiError(413, "audio", f"Fichier trop volumineux : maximum {limit / 1e6:.0f} Mo.")
    if not data:
        raise ApiError(422, "audio", "Aucun son reçu.")
    return stream(calls.audio(call, bytes(data), heard))


@router.post("/{call_id}/cancel")
async def cancel(call_id: str, request: Request):
    """La personne parle pendant la voix de l'agente : la suite de la réponse n'est plus synthétisée."""
    calls = calls_of(request)
    return {"was_speaking": calls.cancel(calls.get(call_id))}


@router.get("/{call_id}/audio/{number}")
async def reply_audio(call_id: str, number: int, request: Request):
    _, data = calls_of(request).get(call_id).clips.get(number, (0, None))
    if data is None:
        raise ApiError(404, "audio", "Cette réponse vocale n'est plus disponible.")
    return Response(data, media_type="audio/wav")


@router.delete("/{call_id}", status_code=204)
async def hang_up(call_id: str, request: Request):
    calls = calls_of(request)
    calls.close(calls.get(call_id))
