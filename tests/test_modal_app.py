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

    p = load_config("configs/study.yaml").prices
    assert modal_app.MACHINES["gpu"]["cpu"] == p.gpu_machine_cores
    assert modal_app.MACHINES["gpu"]["memory"] == p.gpu_machine_gib * 1024
    assert modal_app.MACHINES["sim"]["cpu"] == p.sim_machine_cores
    assert modal_app.MACHINES["sim"]["memory"] == p.sim_machine_gib * 1024
    assert modal_app._rates() == {"gpu": p.gpu_machine, "sim": p.sim_machine}
