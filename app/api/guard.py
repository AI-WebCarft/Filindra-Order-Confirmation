"""Protection du serveur local : seules les pages servies par ce serveur peuvent l'appeler.

Écouter sur 127.0.0.1 ne suffit pas : n'importe quel site ouvert dans le navigateur peut viser cette adresse.
- `Host` doit être local (bloque le « DNS rebinding ») ;
- `Origin`, s'il est présent, doit être celui du serveur lui-même (bloque les requêtes d'autres sites).
"""

from __future__ import annotations

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse

LOCAL_HOSTS = {"127.0.0.1", "localhost"}

HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; img-src 'self' data:; media-src 'self' blob:; "
        "connect-src 'self'; object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Permissions-Policy": "microphone=(self), camera=(), geolocation=()",
}


class LocalOnly:
    """Intergiciel ASGI simple : ne met jamais la réponse en tampon (les étapes arrivent au fil de l'eau)."""

    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = Headers(scope=scope)
        host, origin = headers.get("host", ""), headers.get("origin")
        api = scope["path"].startswith("/api/")

        async def send_with_headers(message) -> None:
            if message["type"] == "http.response.start":
                out = MutableHeaders(scope=message)
                for key, value in HEADERS.items():
                    out[key] = value
                # API : données de conversation, jamais gardées par le navigateur. Fichiers : revalidés.
                out["Cache-Control"] = "no-store" if api else "no-cache"
            await send(message)

        if host.rsplit(":", 1)[0] not in LOCAL_HOSTS or (origin is not None and origin != f"http://{host}"):
            refusal = JSONResponse({"code": "forbidden", "message": "Requête refusée : origine non locale."}, 403)
            return await refusal(scope, receive, send_with_headers)
        await self.app(scope, receive, send_with_headers)
