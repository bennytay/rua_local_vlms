import pytest

from rua_vlm.cli import COLLECT_OFFSET, PRACTICE_OFFSET
from rua_vlm.tasks import HELD_OUT_COLOUR, EpisodeSpec, eval_specs, instruction_for, training_specs


def test_training_never_uses_evaluation_starts_or_the_held_out_colour():
    collect = training_specs(55, recoloured=0.4, offset=COLLECT_OFFSET)
    practice = training_specs(50, recoloured=0.4, offset=PRACTICE_OFFSET)
    assert len(collect) == 550 and all(s.training for s in collect + practice)
    assert HELD_OUT_COLOUR not in {s.colour for s in collect + practice}
    assert not {(s.task, s.seed) for s in collect} & {(s.task, s.seed) for s in practice}
    share = sum(s.colour != "black" for s in collect) / len(collect)
    assert 0.3 < share < 0.5
    assert collect == training_specs(55, recoloured=0.4, offset=COLLECT_OFFSET)  # a resumed run asks for the same


def test_a_run_cut_short_covers_all_tasks():
    assert {s.task for s in training_specs(55, recoloured=0.4)[:10]} == set(range(10))


def test_evaluation_is_on_stored_starts_and_grows():
    specs = eval_specs(20)
    assert len({s.id for s in specs}) == 200 and not any(s.training for s in specs)
    assert specs[:100] == eval_specs(10)  # asking for more later keeps the attempts already played


def test_bad_specs_are_refused():
    for bad in (dict(task=10, seed=0), dict(task=0, seed=50), dict(task=0, seed=0, colour="pink")):
        with pytest.raises(ValueError):
            EpisodeSpec(**bad)


def test_the_instruction_names_the_colour():
    text = "pick up the black bowl on the stove and place it on the plate"
    assert instruction_for(text, "black") == text
    assert instruction_for(text, "red") == "pick up the red bowl on the stove and place it on the plate"
    with pytest.raises(ValueError):
        instruction_for("open the drawer", "red")
