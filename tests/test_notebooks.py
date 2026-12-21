"""Les notebooks versionnés doivent correspondre exactement à tools/make_notebooks.py (et donc au code de src/)."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_notebooks", ROOT / "tools" / "make_notebooks.py")
mk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mk)


@pytest.mark.parametrize("name,cells", [
    ("03_stt_data_prep.ipynb", mk.NB03), ("04_stt_scratch_train.ipynb", mk.NB04), ("05_tts_data_prep.ipynb", mk.NB05),
    ("03b_stt_common_voice.ipynb", mk.NB03B), ("04b_stt_scratch_v2.ipynb", mk.NB04B),
    ("04b_stt_scratch_v2_kaggle.ipynb", mk.NB04B_KAGGLE), ("04k_transfert_kaggle.ipynb", mk.NB04K),
])
def test_notebook_up_to_date(name, cells):
    on_disk = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    assert on_disk == mk.notebook(cells), f"Régénérer : python tools/make_notebooks.py ({name})"


@pytest.mark.parametrize("name", ["03_stt_data_prep.ipynb", "04_stt_scratch_train.ipynb", "05_tts_data_prep.ipynb",
                                  "03b_stt_common_voice.ipynb", "04b_stt_scratch_v2.ipynb",
                                  "04b_stt_scratch_v2_kaggle.ipynb", "04k_transfert_kaggle.ipynb"])
def test_notebook_has_approval_warning(name):
    nb = json.loads((ROOT / "notebooks" / name).read_text(encoding="utf-8"))
    assert "Seuil d'approbation" in "".join(nb["cells"][0]["source"])
