import json

from rua_vlm.cli import main
from rua_vlm.config import load_config
from rua_vlm.costs import Throughput, project
from rua_vlm.sim.suites import eval_episodes, stratified_sample


def test_cli_rollout_and_samples_on_mock(tmp_path, capsys):
    eps = tmp_path / "eps"
    main(["--config", "configs/smoke.yaml", "rollout", "--policy", "oracle:0.003", "--benchmark", "mock",
          "--output", str(eps), "--per-task", "3", "--workers", "1"])
    counts = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert counts["done"] == 6 and counts["success"] >= 5
    main(["--config", "configs/smoke.yaml", "samples", "build", str(eps), "--output", str(tmp_path / "s"),
          "--successes-only"])
    assert "wrote" in capsys.readouterr().out


def test_cost_projection_in_budget():
    cfg = load_config("configs/study.yaml")
    lines = project(cfg, Throughput(), seeds=3)
    total = sum(ln.dollars for ln in lines)
    assert 50 < total < 400  # an estimate; the point is it is computed, finite and plausible


def test_suites():
    assert len(eval_episodes("libero_spatial")) == 500
    assert len(eval_episodes("libero_pro_spatial", per_task=2)) == 20
    from rua_vlm.sim.suites import EpisodeSpec

    specs = [EpisodeSpec("b", "s", t, 0) for t in range(2402)]
    a, b = stratified_sample(specs, 500, 0), stratified_sample(specs, 500, 0)
    assert a == b and len({s.task for s in a}) == 500 and max(s.task for s in a) > 2300
