from pathlib import Path

import pytest

from voice_secretary.config import PROJECT_ROOT, ConfigError, load_config


def test_default_config_loads():
    cfg = load_config()
    assert cfg.language == "fr"
    assert cfg.seed == 42
    assert (cfg.stt_model, cfg.nlu_model, cfg.tts_model) == ("stt-scratch", "nlu-scratch", "pocket-tts-estelle")
    assert cfg.stt_sample_rate == 16000
    assert cfg.logs_dir == PROJECT_ROOT / "logs"


def _write(tmp_path: Path, text: str) -> Path:
    p = tmp_path / "config.yaml"
    p.write_text(text, encoding="utf-8")
    return p


def test_missing_file(tmp_path):
    with pytest.raises(ConfigError):
        load_config(tmp_path / "absent.yaml")


def test_missing_section(tmp_path):
    with pytest.raises(ConfigError, match="Sections manquantes"):
        load_config(_write(tmp_path, "project: {language: fr, seed: 1}\n"))


def test_rejects_non_french(tmp_path):
    base = load_config().raw
    text = (PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8")
    assert base["project"]["language"] == "fr"
    with pytest.raises(ConfigError, match="français"):
        load_config(_write(tmp_path, text.replace("language: fr", "language: en")), root=tmp_path)


def test_relative_paths_resolved_from_root(tmp_path):
    text = (PROJECT_ROOT / "configs" / "config.yaml").read_text(encoding="utf-8")
    cfg = load_config(_write(tmp_path, text), root=tmp_path)
    assert cfg.orders_db == tmp_path / "data" / "orders" / "orders.sqlite"
