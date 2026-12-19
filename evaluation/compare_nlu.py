"""Même phrase, plusieurs modèles de compréhension, sans rien modifier (base en mémoire).

    .venv\\Scripts\\python.exe evaluation\\compare_nlu.py "je veux annuler la 1042" nlu-scratch qwen2.5-0.5b
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_secretary.service import VoiceSecretaryService  # noqa: E402

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(json.dumps(VoiceSecretaryService().compare_nlu(sys.argv[1], sys.argv[2:] or ["nlu-scratch"]),
                     ensure_ascii=False, indent=1))
