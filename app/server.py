"""Serveur local de l'interface premium.

Lancer :  .venv\\Scripts\\python.exe app\\server.py    puis ouvrir http://127.0.0.1:7860
Même port que app/gradio_app.py : les deux applications ne tournent jamais ensemble (RAM).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):   # avant tout import de torch
    os.environ.setdefault(_var, "2")
os.environ.setdefault("HF_HUB_OFFLINE", "1")          # modèles déjà en cache : aucune requête réseau en démo
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))   # paquet api/

HOST, PORT = "127.0.0.1", 7860


def main() -> None:
    import uvicorn

    from api import create_app
    from voice_secretary.service import VoiceSecretaryService

    port = int(os.environ.get("PORT", PORT))
    print(f"VoiceSecretary AI : http://{HOST}:{port}  (Ctrl+C pour arrêter)", flush=True)
    uvicorn.run(create_app(VoiceSecretaryService()), host=HOST, port=port, ws="none", log_level="warning",
                server_header=False, timeout_graceful_shutdown=5)


if __name__ == "__main__":
    main()
