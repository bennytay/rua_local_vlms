import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("modal")

APP = Path(__file__).resolve().parents[1] / "infra" / "modal_app.py"


@pytest.fixture(scope="module")
def modal_app():
    spec = importlib.util.spec_from_file_location("modal_app", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_nothing_runs_without_confirm(modal_app, capsys):
    assert modal_app._plan([("sft", "gpu", 30.0)], confirm=False) is False
    out = capsys.readouterr().out
    assert "Nothing was started" in out and "cap 30 h" in out


def test_machine_rates_match_the_cost_config(modal_app):
    from rua_vlm.config import load_config

    p = load_config("configs/modal.yaml").prices
    core, gib = 0.0472, 0.0080  # Modal list prices per core-hour and GiB-hour
    for name, gpu_rate, rate in (("gpu", 2.689, p.gpu_per_hour), ("sim", 0.742, p.sim_per_hour),
                                 ("cpu", 0.0, modal_app.CPU_PER_HOUR)):
        m = modal_app.MACHINES[name]
        assert rate == pytest.approx(gpu_rate + m["cpu"] * core + m["memory"] / 1024 * gib, abs=0.01)
    assert modal_app._rates("configs/modal.yaml")["gpu"] == p.gpu_per_hour
    with pytest.raises(SystemExit):
        modal_app._rates("configs/study.yaml")  # RunPod prices must not be used for Modal caps


def test_a_failed_step_stops_the_ones_after_it(modal_app, monkeypatch):
    calls = []

    def call(machine, script, env, hours):
        calls.append((machine, script, env["EVALS"]))
        return {"status": "ok" if script == "practice.sh" else "failed (1)", "hours": 0.1}

    monkeypatch.setattr(modal_app, "_call", call)
    steps = [("practice", "sim", "practice.sh", 1), ("train", "gpu", "score_and_distill.sh", 1), ("test", "sim", "eval.sh", 1)]
    with pytest.raises(SystemExit, match="train stopped"):
        modal_app._run(steps, True, env={"EVALS": "x=y"})
    assert [c[1] for c in calls] == ["practice.sh", "score_and_distill.sh"]


def test_every_script_named_here_exists(modal_app):
    import re

    scripts = set(re.findall(r'"(\w+\.sh)"', APP.read_text()))
    assert len(scripts) == 7 and all((APP.parent / "steps" / s).exists() for s in scripts)


def test_a_preempted_step_does_not_get_a_new_cap(modal_app, tmp_path, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(modal_app.time, "time", lambda: clock[0])
    assert modal_app._hours_left("run", 3.0, tmp_path) == 3.0
    clock[0] += 2 * 3600
    assert modal_app._hours_left("run", 3.0, tmp_path) == 1.0
    assert modal_app._hours_left("another", 3.0, tmp_path) == 3.0
