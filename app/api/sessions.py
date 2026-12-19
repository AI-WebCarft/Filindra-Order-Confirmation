"""Conversation : ouvrir un appel, envoyer du texte ou de la voix, écouter la réponse, raccrocher."""

from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, StringConstraints

from api.calls import ApiError, CallManager
from voice_secretary import registry
from voice_secretary.service import Selection

router = APIRouter(prefix="/api/sessions")


class Models(BaseModel):
    """Modèles choisis ; un champ absent prend la valeur de configs/config.yaml."""

    stt: str | None = None
    nlu: str | None = None
    tts: str | None = None
    reply_mode: Literal["templates", "generative"] = "templates"


class Message(BaseModel):
    text: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


def calls_of(request: Request) -> CallManager:
    return request.app.state.calls


def check_model(kind: str, name: str) -> str:
    if name not in {spec.name for spec in registry.list_models(kind)}:
        raise ApiError(422, "model", f"Modèle {kind} inconnu.")
    return name


def selection_of(models: Models, calls: CallManager) -> Selection:
    cfg = calls.service.config
    return Selection(stt=check_model("stt", models.stt or cfg.stt_model),
                     nlu=check_model("nlu", models.nlu or cfg.nlu_model),
                     tts=check_model("tts", models.tts or cfg.tts_model), reply_mode=models.reply_mode)


def stream(lines) -> StreamingResponse:
    return StreamingResponse(lines, media_type="application/x-ndjson")


@router.post("")
async def start(models: Models, request: Request):
    calls = calls_of(request)
    return stream(calls.start(selection_of(models, calls)))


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
    return stream(calls.text(calls.get(call_id), message.text))


@router.post("/{call_id}/audio")
async def audio(call_id: str, request: Request):
    """Corps brut (WAV, FLAC, OGG ou MP3). La taille est contrôlée pendant la réception."""
    calls = calls_of(request)
    call = calls.get(call_id)
    limit, data = calls.service.audio_limits.max_bytes, bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > limit:
            raise ApiError(413, "audio", f"Fichier trop volumineux : maximum {limit / 1e6:.0f} Mo.")
    if not data:
        raise ApiError(422, "audio", "Aucun son reçu.")
    return stream(calls.audio(call, bytes(data)))


@router.get("/{call_id}/audio/{number}")
async def reply_audio(call_id: str, number: int, request: Request):
    data = calls_of(request).get(call_id).replies.get(number)
    if data is None:
        raise ApiError(404, "audio", "Cette réponse vocale n'est plus disponible.")
    return Response(data, media_type="audio/wav")


@router.delete("/{call_id}", status_code=204)
async def hang_up(call_id: str, request: Request):
    calls = calls_of(request)
    calls.close(calls.get(call_id))
