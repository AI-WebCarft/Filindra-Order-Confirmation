import json

import numpy as np
import pytest

from voice_secretary.logging_utils import SessionLogger, read_events
from voice_secretary.nlu.base import Intent, NLUResult, SlotType


def test_log_and_read_back(tmp_path):
    path = tmp_path / "logs" / "session.jsonl"
    logger = SessionLogger(path, session_id="abc")
    logger.log("session_start")
    logger.log("nlu_result", turn=1, result=NLUResult(
        intent=Intent.ANNULER_COMMANDE, slots={SlotType.NUMERO_COMMANDE: "1042"}, model_name="test",
    ))
    logger.log("stt_result", turn=1, text="je veux annuler", latency_s=np.float32(0.25))

    events = list(read_events(path))
    assert [e["event"] for e in events] == ["session_start", "nlu_result", "stt_result"]
    assert all(e["session_id"] == "abc" for e in events)
    nlu = events[1]["data"]["result"]
    assert nlu["intent"] == "annuler_commande"
    assert nlu["slots"] == {"numero_commande": "1042"}
    assert events[2]["data"]["latency_s"] == pytest.approx(0.25)


def test_french_text_kept_readable(tmp_path):
    path = tmp_path / "s.jsonl"
    SessionLogger(path, "s").log("assistant_reply", text="Votre commande est annulée.")
    assert "annulée" in path.read_text(encoding="utf-8")


def test_unknown_event_type_rejected(tmp_path):
    with pytest.raises(ValueError):
        SessionLogger(tmp_path / "s.jsonl", "s").log("delete_database")


def test_corrupted_line_skipped(tmp_path):
    path = tmp_path / "s.jsonl"
    SessionLogger(path, "s").log("session_start")
    with path.open("a", encoding="utf-8") as f:
        f.write('{"interrompu": \n')
    assert len(list(read_events(path))) == 1
    with pytest.raises(json.JSONDecodeError):
        list(read_events(path, skip_invalid=False))


def test_missing_file_yields_nothing(tmp_path):
    assert list(read_events(tmp_path / "absent.jsonl")) == []
