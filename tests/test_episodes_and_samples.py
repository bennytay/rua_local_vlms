from collections import Counter

import pytest

from rua_vlm.data.lengths import cut_off_share, lengths
from rua_vlm.data.samples import read_samples, rollout_samples, sft_samples, write_samples
from rua_vlm.episodes import EpisodeWriter, read_episodes, read_metas
from tests.helpers import episode, turn


def test_episodes_survive_a_round_trip_and_resume(tmp_path):
    first = episode("a")
    with EpisodeWriter(tmp_path) as w:
        w.write(first)
    with EpisodeWriter(tmp_path) as w:
        w.write(first)  # already there
        w.write(episode("b", success=False))
    back = list(read_episodes(tmp_path))
    assert [e.id for e in back] == ["a", "b"] and back[0] == first
    assert [m["success"] for m in read_metas(tmp_path)] == [True, False]
    assert next(read_episodes(tmp_path, with_images=False)).images == []


def test_sft_keeps_only_clean_turns_of_successful_runs():
    e = episode(turns=[turn("good()"), turn("bad()", error="NameError"), turn("cut(", finish_reason="length"),
                       turn("syntax error here"), turn(calls=["finish"], code=None), turn("more()", (1,))])
    dropped = Counter()
    kept = list(sft_samples(e, dropped))
    assert [s.turn for s in kept] == [0, 5]
    assert dropped == {"script failed": 1, "reply cut off": 1, "script does not parse": 1,
                       "not exactly one python call": 1}
    assert kept[1].images == [e.images[1]]  # only its own pictures
    assert kept[0].prompt == e.turns[0].prompt and kept[0].target == e.turns[0].reply + "<|im_end|>"
    assert list(sft_samples(episode(success=False))) == []


def test_semi_opd_uses_failed_runs_and_failed_scripts():
    e = episode(success=False, turns=[turn("bad()", error="NameError"), turn("cut(", finish_reason="length")])
    assert [s.turn for s in rollout_samples(e)] == [0]


def test_sample_shards_keep_everything(tmp_path):
    samples = [s for i in range(20) for s in sft_samples(episode(f"e{i}"))]
    assert write_samples(samples, str(tmp_path), shard_size=7) == 40
    back = list(read_samples(str(tmp_path), shuffle_buffer=8))
    assert sorted(s.key for s in back) == sorted(s.key for s in samples)
    by_key = {s.key: s for s in back}
    assert all(by_key[s.key] == s for s in samples)


def test_lengths():
    stats = lengths([episode()])
    assert stats["prompt + reply tokens"]["max"] == 120 and stats["images per prompt"]["max"] == 2
    assert cut_off_share([episode(turns=[turn(), turn(finish_reason="length")])]) == 0.5
    with pytest.raises(ValueError):
        lengths([episode(turns=[turn(prompt_tokens=None)])])
