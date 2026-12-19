"""Conversation au clavier, sans audio : exactement le même dialogue que l'application.

    .venv\\Scripts\\python.exe tools\\chat_cli.py
    .venv\\Scripts\\python.exe tools\\chat_cli.py --script evaluation\\scenarios\\annulation_reference.txt

Base en mémoire : rien n'est conservé. `--nlu qwen2.5-0.5b --reply generative` reste possible pour les expériences.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "app")]

from agent.conversation import Conversation  # noqa: E402
from agent.evidence import clean_transcript  # noqa: E402
from voice_secretary.service import VoiceSecretaryService  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nlu", default=None, help="modèle de compréhension (défaut : configuration)")
    parser.add_argument("--reply", choices=["templates", "generative"], default="templates")
    parser.add_argument("--script", type=Path, help="fichier de phrases à rejouer, une par ligne")
    args = parser.parse_args()

    service = VoiceSecretaryService()
    nlu, _ = service.get_model("nlu", args.nlu or service.config.nlu_model)
    session = service.new_session(persistent=False)
    conversation = Conversation(session, service.faq)
    print(f"Assistante : {conversation.start(nlu.name, args.reply)}")
    generator = nlu if args.reply == "generative" and hasattr(nlu, "generate_reply") else None
    lines = args.script.read_text(encoding="utf-8").splitlines() if args.script else iter(lambda: input("\nClient : "), None)
    try:
        for text in lines:
            if not text.strip():
                continue
            if args.script:
                print(f"\nClient : {text.strip()}")
            turn = conversation.turn(clean_transcript(text), nlu, generator=generator)
            p = turn.proposal
            print(f"  [modèle] {p.intent.value if p else turn.error} {({k.value: v for k, v in p.slots.items()}) if p else ''}")
            print(f"  [Python] {turn.decision.kind.value}")
            print(f"Assistante : {turn.reply}")
    except (EOFError, KeyboardInterrupt):
        pass
    conversation.finish(service.logs.redact)
    print(f"\nJournal : {session.logger.path}")


if __name__ == "__main__":
    main()
