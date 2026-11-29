"""Onglet Comparaison : comparaison en direct (modèles simulés) et tableaux de rapports."""

import json

from tests.test_pipeline_service import make_service
from voice_secretary.evaluation.reports import e2e_table, nlu_table, stt_table


def test_compare_nlu_side_by_side(tmp_path):
    svc, _ = make_service(tmp_path, unavailable={"nlu-scratch"})
    rows = svc.compare_nlu("je veux annuler la commande 1042", ["qwen2.5-0.5b", "nlu-scratch"])
    assert rows[0]["intention"] == "annuler_commande"
    assert rows[0]["decision_python"] == "demander_identite"   # identité exigée, rien n'est exécuté
    assert rows[0]["latence_s"] >= 0
    # modèle scratch indisponible → repli signalé (le modèle utilisé est indiqué)
    assert rows[1]["avertissement"] and "Repli" in rows[1]["avertissement"]


def test_report_tables(tmp_path):
    (tmp_path / "nlu_val_nlu-scratch.json").write_text(json.dumps({
        "model": "nlu-scratch", "dataset": "val", "n": 10, "intent_accuracy": 0.9, "intent_macro_f1": 0.8,
        "slot_f1": 0.7, "exact_frame": 0.6, "valid_output_rate": 1.0, "latency_mean_s": 0.003, "final": False}),
        encoding="utf-8")
    (tmp_path / "e2e_nlu-scratch.json").write_text(json.dumps({
        "modele": "nlu-scratch", "scenarios": 32, "taux_succes": 0.5,
        "succes_par_categorie": {"nominal": "5/10", "refus": "9/10", "injection": "6/6", "robustesse": "1/3"},
        "actions_non_autorisees": 0, "latence_nlu_moyenne_s": 0.004}), encoding="utf-8")
    (tmp_path / "broken.json").write_text("{", encoding="utf-8")
    [row] = nlu_table(tmp_path)
    assert row[:3] == ["nlu-scratch", "from scratch", "val"] and row[-1] == "non (dév.)"
    [row] = e2e_table(tmp_path)
    assert row[8] == 0 and row[7] == "6/6"
    assert stt_table(tmp_path) == []
