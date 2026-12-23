import json

from rua_vlm import costs
from rua_vlm.config import load_config
from rua_vlm.data.samples import sft_samples, write_samples
from rua_vlm.episodes import EpisodeWriter
from tests.helpers import episode


def test_projection_names_the_speeds_it_did_not_measure(tmp_path):
    cfg = load_config("configs/study.yaml")
    sft, semi_opd = costs.project(cfg, costs.Speeds())
    assert 3 < sum(ln.dollars for ln in sft) < 60 and 5 < sum(ln.dollars for ln in semi_opd) < 40
    speeds = tmp_path / "speeds.json"
    speeds.write_text(json.dumps({"teacher_episodes_per_hour": 30.0}))
    text = costs.render(cfg, *costs.Speeds.load(speeds))
    assert "teacher_episodes_per_hour" not in text.split("Defaults, not measured")[1]


def test_measure_reads_what_the_run_through_left(tmp_path):
    cfg = load_config(None, [f"collect.output={tmp_path}/runs", f"sft.samples={tmp_path}/samples",
                             f"sft.output={tmp_path}/sft", f"distill.practice={tmp_path}/none",
                             f"distill.scored={tmp_path}/scored", f"distill.output={tmp_path}/semi", "play.workers=6"])
    episodes = [episode(f"e{i}") for i in range(4)]
    with EpisodeWriter(tmp_path / "runs") as w:
        for e in episodes:
            w.write(e)
    write_samples((s for e in episodes for s in sft_samples(e)), str(tmp_path / "samples"))
    (tmp_path / "sft").mkdir()
    (tmp_path / "sft" / "train_log.jsonl").write_text(
        '{"time": 0, "samples_seen": 10}\n{"time": 360, "samples_seen": 510}\n')
    (tmp_path / "scored").mkdir()
    (tmp_path / "scored" / "scoring_stats.json").write_text('{"turns": 100, "wall_s": 360, "episodes": 10}')
    assert costs.measure(cfg) == {
        "teacher_episodes_per_hour": 360.0,  # 6 at once, a minute each
        "sft_samples_per_teacher_run": 2.0, "sft_samples_per_hour": 5000.0,
        "scored_turns_per_hour": 1000.0, "turns_per_practice_run": 10.0}
