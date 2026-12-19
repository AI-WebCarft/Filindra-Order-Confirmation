"""API HTTP locale de l'interface premium, au-dessus de VoiceSecretaryService (inchangé)."""

from __future__ import annotations

import mimetypes
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from api import library, sessions
from api.calls import ApiError, CallManager
from api.guard import LocalOnly
from voice_secretary.service import VoiceSecretaryService

WEB_DIR = Path(__file__).resolve().parents[1] / "web"

# Windows peut déclarer .js en text/plain dans le registre : les modules seraient alors refusés par le navigateur.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")


def create_app(service: VoiceSecretaryService, web_dir: Path = WEB_DIR) -> FastAPI:
    calls = CallManager(service)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        calls.shutdown()

    # Pas de page de documentation automatique : elle chargerait des scripts depuis Internet.
    app = FastAPI(title="VoiceSecretary AI", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.calls = calls
    app.add_middleware(LocalOnly)

    @app.exception_handler(ApiError)
    async def expected(_request, exc: ApiError):
        return JSONResponse({"code": exc.code, "message": exc.message}, exc.status)

    @app.exception_handler(RequestValidationError)
    async def invalid(_request, _exc):          # sans recopier ce qui a été envoyé
        return JSONResponse({"code": "invalid", "message": "Demande incomplète ou incorrecte."}, 422)

    app.include_router(sessions.router)
    app.include_router(library.router)
    app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
    return app
