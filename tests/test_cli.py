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


def test_cost_measure_scales_short_rollouts_by_reference_turns(tmp_path):
    from rua_vlm.cost_measure import measure
    from rua_vlm.episodes import Episode, EpisodeWriter

    def write(path, turns_list):
        with EpisodeWriter(path) as w:
            for i, t in enumerate(turns_list):
                w.write(Episode(id=f"e{i}", messages=[], images=[], meta={"num_turns": t, "success": True}))

    write(tmp_path / "roll", [2, 2, 2, 2])     # untrained student: 8 turns in 60 s
    write(tmp_path / "ref", [20, 20])          # reference: 20 turns per episode
    tp, missing = measure(rollouts=str(tmp_path / "roll"), rollout_wall_s=60.0, scoring=None, sft_log=None,
                          distill_log=None, reference=str(tmp_path / "ref"))
    assert missing == ["distill_samples_per_hour", "sft_samples_per_hour", "teacher_scored_turns_per_hour"]
    assert tp.turns_per_episode == 20
    assert tp.rollout_episodes_per_hour == 8 * 60 / 20  # 480 turns/h / 20 turns per episode


def test_scoring_problem_flags_dead_teacher():
    from rua_vlm.cli import scoring_problem

    assert scoring_problem({"episodes": 40, "turns": 300, "failed": 2}) is None
    assert "no turn" in scoring_problem({"episodes": 40, "turns": 0, "failed": 320})
    # the 2026-12-21 cost test: the teacher ran out of memory after 5 turns
    assert "315 of 320" in scoring_problem({"episodes": 40, "turns": 5, "failed": 315})


def test_measure_takes_the_fastest_scoring_run(tmp_path):
    import json

    from rua_vlm.cost_measure import measure

    for c, wall in [(16, 360.0), (6, 120.0)]:   # 160 turns each
        (tmp_path / f"c{c}.json").write_text(json.dumps({"turns": 160, "wall_s": wall, "concurrency": c}))
    tp, missing = measure(rollouts=None, rollout_wall_s=None, scoring=[str(tmp_path / "c16.json"),
                          str(tmp_path / "c6.json")], sft_log=None, distill_log=None)
    assert tp.teacher_scored_turns_per_hour == 160 * 30 and tp.scoring_concurrency == 6
    assert "teacher_scored_turns_per_hour" not in missing
