"""Règles du §2.8 : chaque déclencheur du plan de repli est obligatoire et vérifié."""

from datetime import date

import pytest

from voice_secretary.training.tts_budget import Action as A, Phase, TTSExperiment

TODAY = date(2026, 12, 1)
DEADLINE = "2027-01-15"


def exp(**kw):
    return TTSExperiment(deadline=DEADLINE, **kw)


def test_deadline_is_mandatory():
    with pytest.raises((TypeError, ValueError)):
        TTSExperiment(deadline="")
    with pytest.raises(TypeError):
        TTSExperiment()


def test_m0_fix_then_switch():
    e = exp()
    assert e.next_action(TODAY)[0] is A.CONTINUE
    e.add_hours(3.0)
    assert e.next_action(TODAY)[0] is A.FIX_PIPELINE
    e.add_hours(2.0)
    action, reason = e.next_action(TODAY)
    assert action is A.SWITCH_REPLI1 and "M0" in reason


def test_m2_missing_at_half_budget_forces_repli1():
    e = exp()
    e.reach("M0")
    e.add_hours(9.9)
    assert e.next_action(TODAY)[0] is A.CONTINUE
    e.add_hours(0.1)
    assert e.next_action(TODAY)[0] is A.SWITCH_REPLI1


def test_m2_reached_allows_vits_up_to_20h():
    e = exp()
    for m in ("M0", "M1", "M2"):
        e.reach(m)
    e.add_hours(19.0)
    assert e.next_action(TODAY)[0] is A.CONTINUE
    e.add_hours(1.0)
    assert e.next_action(TODAY)[0] is A.STOP_EVALUATE


def test_full_fallback_path_fits_20h():
    e = exp()
    e.reach("M0")
    e.add_hours(10.0)
    e.apply(*e.next_action(TODAY))
    assert e.phase is Phase.REPLI1
    e.add_hours(6.0)
    e.apply(*e.next_action(TODAY))
    assert e.phase is Phase.REPLI2
    e.add_hours(3.9)
    assert e.next_action(TODAY)[0] is A.CONTINUE
    e.add_hours(0.1)
    action, _ = e.next_action(TODAY)
    assert action is A.STOP_EVALUATE and e.training_hours == pytest.approx(20.0)
    assert [t["vers"] for t in e.log] == ["repli1", "repli2"]


def test_repli1_success_stops():
    e = exp(phase="repli1")
    e.reach("R1_intelligible")
    assert e.next_action(TODAY)[0] is A.STOP_EVALUATE


def test_deadline_overrides_everything():
    e = exp()
    assert e.next_action(date(2027, 1, 15)) == (A.STOP_EVALUATE, "date limite atteinte")


def test_eval_hours_counted_separately():
    e = exp()
    e.reach("M0")
    e.add_hours(1.5, phase="eval")
    assert e.training_hours == 0.0 and e.eval_budget_left() == pytest.approx(0.5)


def test_persistence(tmp_path):
    e = exp()
    e.reach("M0")
    e.add_hours(4.2)
    e.save(tmp_path / "etat.json")
    again = TTSExperiment.load(tmp_path / "etat.json")
    assert again.hours["vits"] == 4.2 and again.milestones == ["M0"] and again.phase is Phase.VITS
