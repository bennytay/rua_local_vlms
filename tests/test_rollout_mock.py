import random

from rua_vlm.chat import assistant_message
from rua_vlm.config import ContextConfig
from rua_vlm.context import ContextBuilder
from rua_vlm.data.samples import label_samples, sft_samples
from rua_vlm.episodes import EpisodeWriter, read_episodes, read_metas
from rua_vlm.policies.base import PolicyOutput
from rua_vlm.policies.scripted import ScriptedExpert
from rua_vlm.rollout import LoopConfig, RolloutJob, run_episode, run_many
from rua_vlm.sim.mock import MockSession
from rua_vlm.sim.suites import EpisodeSpec
from rua_vlm.tools import compact_tools


def test_scripted_expert_solves_mock_world():
    builder = ContextBuilder(ContextConfig())
    wins = 0
    for seed in range(20):
        ep = run_episode(MockSession(seed), ScriptedExpert(), builder, compact_tools(), episode_id=f"e{seed}")
        wins += ep.success
        assert ep.meta["end_reason"] in ("success", "no_action")
        assert len([p for m in ep.messages if isinstance(m.get("content"), list)
                    for p in m["content"] if p["type"] == "image"]) == len(ep.images)
    assert wins >= 18


class Jittery:
    """A poor student: random small moves, sometimes malformed output."""

    name = "jittery"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def act(self, prompt, images, tools, *, session=None):
        if not any(m.get("role") == "tool" for m in prompt):
            call = {"id": "c", "function": {"name": "init", "arguments": {}}}
        else:
            call = {"id": "c", "function": {"name": "move_by",
                                            "arguments": {"eef_position_delta": [self.rng.uniform(-.05, .05), 0, 0]}}}
        msg = assistant_message("", "guess", [call])
        msg["raw"] = "guess</think>..."
        return PolicyOutput(msg, raw=msg["raw"], completion_tokens=7, latency_s=0.01)


def test_dagger_labels_every_turn_and_roundtrip(tmp_path):
    builder = ContextBuilder(ContextConfig())
    ep = run_episode(MockSession(3), Jittery(), builder, compact_tools(), episode_id="d0",
                     loop=LoopConfig(max_turns=12, beta=0.5, seed=1), labeler=ScriptedExpert())
    labels = ep.meta["labels"]
    assert len(labels) == ep.meta["num_turns"] and all(lab is not None for lab in labels)
    with EpisodeWriter(tmp_path / "eps", shard_size=1) as w:
        w.write(ep)
    (back,) = list(read_episodes(tmp_path / "eps"))
    assert back.messages == ep.messages and back.images == ep.images
    samples = label_samples(back, builder)
    assert len(samples) == len(labels)
    assert all(s.target["role"] == "assistant" and "raw" not in s.target for s in samples)
    assert sft_samples(back, builder, turns_per_episode=3)


def test_run_many_resumes(tmp_path):
    job = RolloutJob(policy="scripted", model="unused", context=ContextConfig(), max_turns=30)
    specs = [EpisodeSpec("mock", "mock", 0, i) for i in range(4)]
    counts = run_many(job, specs, str(tmp_path / "out"), workers=1, shard_size=2)
    assert counts["done"] == 4 and counts["errors"] == 0
    again = run_many(job, specs, str(tmp_path / "out"), workers=1)
    assert again["done"] == 4 and len(list(read_metas(tmp_path / "out"))) == 4
