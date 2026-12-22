import pytest

from rua_vlm.episodes import read_metas
from rua_vlm.rollout import MAX_BROKEN_IN_A_ROW, _seed, run_many
from rua_vlm.tasks import eval_specs, training_specs
from tests.helpers import episode


def solves_even_tasks(spec):
    if spec.task == 9:
        raise RuntimeError("the simulator died")
    return episode(spec.id, success=spec.task % 2 == 0, task=spec.task)


def fixed_player(spec):
    return episode(spec.id, task=spec.task)


def always_breaks(spec):
    raise ConnectionError("no server")


def test_broken_episodes_are_played_again_on_the_next_run(tmp_path):
    specs = eval_specs(2)
    counts = run_many(solves_even_tasks, specs, str(tmp_path), workers=3)
    assert counts == {"wanted": 20, "done_before": 0, "played": 18, "succeeded": 10, "broken": 2}
    counts = run_many(fixed_player, specs, str(tmp_path), workers=3)
    assert counts["done_before"] == 18 and counts["played"] == 2
    assert sorted(m["id"] for m in read_metas(tmp_path)) == sorted(s.id for s in specs)


def test_a_dead_server_stops_the_run(tmp_path):
    with pytest.raises(RuntimeError, match="in a row broke; last: ConnectionError"):
        run_many(always_breaks, eval_specs(5), str(tmp_path), workers=2)
    assert MAX_BROKEN_IN_A_ROW < 50


def test_every_episode_samples_differently():
    seeds = {_seed(s, 0) for s in training_specs(55, recoloured=0.4)}
    assert len(seeds) > 545 and max(seeds) + 60 < 2**31
