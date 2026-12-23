import pytest

from rua_vlm.episodes import EpisodeWriter
from rua_vlm.eval.report import report
from rua_vlm.eval.stats import Tally, paired_difference, wilson
from tests.helpers import episode, turn


def test_wilson_behaves_at_the_ends():
    low, high = wilson(0, 200)
    assert low == 0 and 0 < high < 0.03
    low, high = wilson(200, 200)
    assert high == pytest.approx(1) and 0.97 < low < 1
    assert wilson(100, 200)[0] == pytest.approx(0.431, abs=0.002)


def test_paired_difference_uses_the_shared_episodes():
    a = {str(i): True for i in range(10)}
    b = {**{str(i): i < 8 for i in range(10)}, "extra": False}
    mean, low, high = paired_difference(a, b)
    assert mean == pytest.approx(0.2) and low < 0.2 < high
    with pytest.raises(ValueError):
        paired_difference({"x": True}, {"y": True})


def test_tally_counts_scripts():
    t = Tally()
    t.add(episode(turns=[turn(), turn(error="NameError"), turn(calls=[], code=None),
                         turn(calls=["finish"], code=None)], success=False, end="finish"))
    assert (t.scripts, t.script_errors, t.no_script, t.turns) == (2, 1, 1, 4)
    assert t.rate == 0 and t.ends == {"finish": 1}


def _write(root, label, wins, split="black", n=200):
    with EpisodeWriter(root / label / split) as w:
        for i in range(n):
            w.write(episode(f"t{i % 10}/s{i // 10}/black", success=i < wins, task=i % 10))


@pytest.mark.parametrize("wins, advice", [(176, "stop here"), (170, "too close"), (100, "Semi-OPD"), (4, "check the data")])
def test_the_report_gives_the_plans_decision(tmp_path, wins, advice):
    _write(tmp_path, "teacher", 184)
    _write(tmp_path, "sft", wins)
    _write(tmp_path, "sft", 30, split="held_out_colour", n=50)
    text = report(tmp_path)
    assert advice in text and f"({wins}/200)" in text and "(30/50)" in text


@pytest.mark.parametrize("wins, code", [(0, 3), (1, 3), (2, 0)])
def test_gate_stops_a_student_that_learned_nothing(tmp_path, wins, code):
    from rua_vlm.cli import main

    _write(tmp_path, "sft", wins, n=30)
    with pytest.raises(SystemExit) as stop:
        main(["--config", "configs/pilot.yaml", "-o", f"eval.output={tmp_path}", "gate"])
    assert stop.value.code == code
