"""Conversation au clavier (étape 2) : test du dialogue sans audio.

Usage :
    .venv\\Scripts\\python.exe app\\chat_cli.py                       # Qwen, réponses par gabarits (A1)
    .venv\\Scripts\\python.exe app\\chat_cli.py --reply generative    # config A2
    .venv\\Scripts\\python.exe app\\chat_cli.py --script scenario.txt # rejoue un fichier (une phrase par ligne)

La base de commandes est une copie EN MÉMOIRE du fichier de démonstration : rien n'est conservé.
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from voice_secretary import registry  # noqa: E402
from voice_secretary.config import load_config  # noqa: E402
from voice_secretary.dialogue.manager import DialogueManager  # noqa: E402
from voice_secretary.dialogue.policy import SecurityPolicy  # noqa: E402
from voice_secretary.dialogue.state import DialogueState  # noqa: E402
from voice_secretary.logging_utils import SessionLogger  # noqa: E402
from voice_secretary.orders.faq import FAQ  # noqa: E402
from voice_secretary.orders.store import OrderStore  # noqa: E402


def build_manager(nlu_name: str, reply_mode: str, state: DialogueState) -> DialogueManager:
    cfg = load_config()
    store = OrderStore.from_seed(cfg.data_dir / "orders" / "orders_seed.json")
    faq = FAQ.from_json(cfg.data_dir / "faq" / "faq_fr.json")
    nlu = registry.create("nlu", nlu_name)
    logger = SessionLogger(cfg.logs_dir / cfg.session_log_name.format(session_id=state.session_id),
                           state.session_id)
    generator = nlu if reply_mode == "generative" else None
    return DialogueManager(nlu, SecurityPolicy(store, faq), logger, reply_mode, generator)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nlu", default=None, help="nom du modèle de compréhension (défaut : config)")
    parser.add_argument("--reply", choices=["templates", "generative"], default="templates")
    parser.add_argument("--script", type=Path, help="fichier de phrases à rejouer")
    args = parser.parse_args()

    state = DialogueState()
    manager = build_manager(args.nlu or load_config().nlu_model, args.reply, state)
    print(f"Assistante : {manager.start(state)}")

    lines = args.script.read_text(encoding="utf-8").splitlines() if args.script else None
    while True:
        if lines is not None:
            if not lines:
                break
            text = lines.pop(0).strip()
            if not text:
                continue
            print(f"\nClient : {text}")
        else:
            try:
                text = input("\nClient : ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not text:
                continue
        turn = manager.handle_text(text, state)
        p = turn.proposal
        print(f"  [modèle] {p.intent.value if p else 'ERREUR'} {dict((k.value, v) for k, v in p.slots.items()) if p else turn.error}"
              f" ({turn.timings['nlu_s']:.1f} s)")
        print(f"  [Python] {turn.decision.kind.value}")
        print(f"Assistante : {turn.reply}")
    print(f"\nJournal : logs/session_{state.session_id}.jsonl")


if __name__ == "__main__":
    main()
