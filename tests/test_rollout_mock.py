import random

from rua_vlm.chat import assistant_message
from rua_vlm.config import ContextConfig
from rua_vlm.context import ContextBuilder
from rua_vlm.data.samples import sft_samples
from rua_vlm.episodes import EpisodeWriter, read_episodes, read_metas
from rua_vlm.policies.base import PolicyOutput
from rua_vlm.policies.oracle import MockOracle
from rua_vlm.rollout import LoopConfig, RolloutJob, run_episode, run_many
from rua_vlm.sim.mock import MockSession
from rua_vlm.sim.suites import EpisodeSpec
from rua_vlm.tools import compact_tools


def test_oracle_solves_mock_world():
    builder = ContextBuilder(ContextConfig())
    wins = 0
    for seed in range(20):
        ep = run_episode(MockSession(seed), MockOracle(), builder, compact_tools(), episode_id=f"e{seed}")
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


def test_student_episode_roundtrip(tmp_path):
    builder = ContextBuilder(ContextConfig())
    ep = run_episode(MockSession(3), Jittery(), builder, compact_tools(), episode_id="d0",
                     loop=LoopConfig(max_turns=12))
    assert ep.meta["num_turns"] == len(ep.meta["turns"]) > 0
    with EpisodeWriter(tmp_path / "eps", shard_size=1) as w:
        w.write(ep)
    (back,) = list(read_episodes(tmp_path / "eps"))
    assert back.messages == ep.messages and back.images == ep.images
    assert sft_samples(back, builder, turns_per_episode=3)


def test_run_many_resumes(tmp_path):
    job = RolloutJob(policy="oracle", model="unused", context=ContextConfig(), max_turns=30)
    specs = [EpisodeSpec("mock", "mock", 0, i) for i in range(4)]
    counts = run_many(job, specs, str(tmp_path / "out"), workers=1, shard_size=2)
    assert counts["done"] == 4 and counts["errors"] == 0
    again = run_many(job, specs, str(tmp_path / "out"), workers=1)
    assert again["done"] == 4 and len(list(read_metas(tmp_path / "out"))) == 4


def test_tool_content_matches_neso18k_codex_layout():
    from rua_vlm.sim.session import ToolResult

    # Exactly how Neso-18K stores a move result and an error (Codex CLI's MCP wrapper).
    moved = ToolResult('{"task_success": false}', images=[b"a", b"b"]).content(4, wall_s=1.75291)
    assert moved == [{"type": "text", "text": 'Wall time: 1.7529 seconds\nOutput:\n{"task_success": false}\n'},
                     {"type": "image", "index": 4}, {"type": "text", "text": "\n"}, {"type": "image", "index": 5}]
    error = ToolResult("RuntimeError: Task objective is already complete", is_error=True).content(0, wall_s=0.0062)
    assert error == [{"type": "text",
                      "text": "Wall time: 0.0062 seconds\nOutput:\nRuntimeError: Task objective is already complete"}]


def test_run_many_keeps_finished_episodes_when_interrupted(tmp_path, monkeypatch):
    import pytest

    import rua_vlm.rollout as rollout

    job = RolloutJob(policy="oracle", model="unused", context=ContextConfig(), max_turns=30)
    specs = [EpisodeSpec("mock", "mock", 0, i) for i in range(4)]
    real, calls = rollout._worker_run, []

    def stop_on_third(spec):  # a time limit's SIGINT arriving during the third episode
        calls.append(spec)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(spec)

    monkeypatch.setattr(rollout, "_worker_run", stop_on_third)
    with pytest.raises(KeyboardInterrupt):
        run_many(job, specs, str(tmp_path / "out"), workers=1, shard_size=100)
    assert len(list(read_metas(tmp_path / "out"))) == 2


def test_episode_writer_flushes_old_buffers(tmp_path):
    builder = ContextBuilder(ContextConfig())
    ep = run_episode(MockSession(3), Jittery(), builder, compact_tools(), episode_id="d0",
                     loop=LoopConfig(max_turns=4))
    w = EpisodeWriter(tmp_path / "eps", shard_size=100, max_age_s=0.0)
    w.write(ep)   # buffer is already max_age_s old: written now, not at close
    assert len(list(read_metas(tmp_path / "eps"))) == 1
