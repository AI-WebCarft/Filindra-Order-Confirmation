"""Journal des appels, en ligne de commande (outil interne, lecture seule).

    .venv\\Scripts\\python.exe tools\\journal.py            liste des appels
    .venv\\Scripts\\python.exe tools\\journal.py <session>   un appel, avec ce que le modèle propose et ce que Python décide
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_secretary.config import load_config  # noqa: E402
from voice_secretary.log_viewer import conversation_messages, list_sessions, load_session, summarize  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    files = {p.stem.removeprefix("session_"): p for p in list_sessions(load_config().logs_dir)}
    if len(sys.argv) < 2:
        for name, path in files.items():
            s = summarize(load_session(path))
            print(f"{name}  {s['debut']}  {s['tours_client']} tours, {s['actions_executees']} action(s), {s['erreurs']} erreur(s)")
        return
    if sys.argv[1] not in files:
        sys.exit("Appel introuvable.")
    session = load_session(files[sys.argv[1]])
    for m in conversation_messages(session, True):
        print(f"\n[{'client' if m['role'] == 'user' else 'assistante'}] {m['content']}")
    print("\n" + json.dumps(summarize(session), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
