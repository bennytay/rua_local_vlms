"""The agent loop: one episode, and many episodes in parallel simulator processes.

Every stage that plays episodes uses this: teacher checks, Semi-OPD student rollouts,
evaluation, and the closed-loop runs on the Mac. An episode is written as an `Episode` whose
messages are the body after the task (see rua_vlm.context) and whose meta records the outcome,
and per-turn timings.
"""

from __future__ import annotations

import logging
import time
import traceback
import zlib
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Protocol

from .chat import Message
from .config import ContextConfig
from .context import ContextBuilder
from .episodes import Episode, EpisodeWriter
from .policies.base import Policy
from .sim.session import RobotSession, codex_tool_content
from .sim.suites import EpisodeSpec
from .tools import validate_call

log = logging.getLogger(__name__)
MAX_CALLS_PER_TURN = 4
MAX_CONSECUTIVE_EMPTY = 3  # turns without a tool call before the episode is ended


class PromptBuilder(Protocol):
    """ContextBuilder (the student's window) or TeacherContext (Neso's full context)."""

    def build(self, instruction: str, body: list[Message]) -> list[Message]: ...


@dataclass
class LoopConfig:
    max_turns: int = 120


def run_episode(session: RobotSession, policy: Policy, builder: PromptBuilder, tools: list[dict], *,
                episode_id: str, loop: LoopConfig | None = None, extra_meta: dict | None = None) -> Episode:
    loop = loop or LoopConfig()
    body: list[Message] = []
    images: list[bytes] = []
    turns: list[dict[str, Any]] = []
    end_reason, empty_streak = "turn_limit", 0
    start = time.perf_counter()
    sim_s = 0.0

    for _ in range(loop.max_turns):
        prompt = builder.build(session.instruction, body)
        out = policy.act(prompt, images, tools, session=session)
        message = dict(out.message)
        body.append(message)
        turns.append(out.stats())

        calls = message.get("tool_calls", [])[:MAX_CALLS_PER_TURN]
        if not calls:
            empty_streak += 1
            if empty_streak >= MAX_CONSECUTIVE_EMPTY or not out.errors:
                end_reason = "no_action"
                break
            continue
        empty_streak = 0
        for call in calls:
            name, args = call["function"]["name"], call["function"]["arguments"]
            error = validate_call(name, args)
            t0 = time.perf_counter()
            result = session.call(name, args) if error is None else None
            sim_s += time.perf_counter() - t0
            wall_s = time.perf_counter() - t0
            if result is None:
                content = codex_tool_content(error, wall_s)
            else:
                content = result.content(len(images), wall_s=wall_s)
                images.extend(result.images)
            body.append({"role": "tool", "tool_call_id": call["id"], "name": name, "content": content})
            if session.status.done:
                break
        status = session.status
        if status.done:
            end_reason = ("success" if status.success else "task_failure" if status.failed else "action_limit")
            break

    status = session.status
    meta = {
        "source": "rollout",
        "instruction": session.instruction,
        **session.meta,
        **(extra_meta or {}),
        "policy": policy.name,
        "success": bool(status.ever_succeeded or status.success),
        "end_reason": end_reason,
        "num_actions": status.num_actions,
        "num_turns": len(turns),
        "episode_s": time.perf_counter() - start,
        "sim_s": sim_s,
        "turns": turns,
    }
    return Episode(id=episode_id, messages=body, images=images, meta=meta)


# --- many episodes ---------------------------------------------------------------------------


@dataclass
class RolloutJob:
    """Everything a worker process needs, as plain data."""

    policy: str  # rua_vlm.policies.make_policy spec
    model: str  # checkpoint whose chat template renders prompts
    context: ContextConfig
    tools: str = "compact"
    temperature: float = 1.0
    top_p: float = 0.95
    max_new_tokens: int = 4096
    enable_thinking: bool = True
    max_turns: int = 120
    max_actions: int = 200
    resolution: int = 256
    prompt: str = "student"  # "student" (ContextBuilder) or "teacher" (Neso's own context, for Neso-27B)
    teacher_prefix: str | None = None  # teacher_prefix.json from the Neso-18K conversion
    template_kwargs: dict = field(default_factory=dict)  # e.g. {"reasoning_effort": "medium"} for Neso
    extra_meta: dict = field(default_factory=dict)


_WORKER: dict[str, Any] = {}


def _worker_init(job: RolloutJob) -> None:
    from .policies import Sampling, make_policy
    from .tools import get_tools

    sampling = Sampling(temperature=job.temperature, top_p=job.top_p, max_new_tokens=job.max_new_tokens)
    _WORKER["job"] = job
    _WORKER["policy"] = make_policy(job.policy, model=job.model, sampling=sampling,
                                    enable_thinking=job.enable_thinking, template_kwargs=job.template_kwargs)
    if job.prompt == "teacher":
        from .train.teacher import TeacherContext

        teacher = TeacherContext.load(job.teacher_prefix)
        _WORKER["builder"], _WORKER["tools"] = teacher, teacher.tools
    else:
        _WORKER["builder"], _WORKER["tools"] = ContextBuilder(job.context), get_tools(job.tools)


def _worker_run(spec: EpisodeSpec) -> Episode | dict:
    from .sim import make_session

    job: RolloutJob = _WORKER["job"]
    policy = _WORKER["policy"]
    if hasattr(policy, "sampling"):
        from dataclasses import replace

        policy.sampling = replace(policy.sampling, seed=spec.seed * 1_000_003 + zlib.crc32(spec.id.encode()) % 1_000_003)
    try:
        with _closing(make_session(spec, resolution=job.resolution, max_actions=job.max_actions)) as session:
            return run_episode(session, policy, _WORKER["builder"], _WORKER["tools"], episode_id=spec.id,
                               loop=LoopConfig(max_turns=job.max_turns),
                               extra_meta={**job.extra_meta, "spec": spec.to_dict()})
    except Exception:  # noqa: BLE001 - one bad episode must not kill a long run
        return {"id": spec.id, "error": traceback.format_exc()}


class _closing:
    def __init__(self, session):
        self.session = session

    def __enter__(self):
        return self.session

    def __exit__(self, *exc):
        self.session.close()


def run_many(job: RolloutJob, specs: list[EpisodeSpec], output: str, *, workers: int = 8,
             shard_size: int = 100, max_age_s: float | None = 600.0) -> dict[str, int]:
    """Play `specs` with `workers` simulator processes, appending to `output`; resumes.

    Finished episodes are written at least every `max_age_s` seconds, and on interruption (SIGINT from
    a time limit) the buffer is written before exiting, so a cut-short or preempted run keeps its work.
    """
    writer = EpisodeWriter(output, shard_size=shard_size, max_age_s=max_age_s)
    todo = [s for s in specs if s.id not in writer.done_ids]
    counts = {"done": len(specs) - len(todo), "success": 0, "errors": 0}
    log.info("%d episodes to play (%d already done)", len(todo), counts["done"])
    try:
        if workers <= 1:
            _worker_init(job)
            for s in todo:
                _collect(_worker_run(s), writer, counts)
        else:
            pool = ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(job,))
            try:
                pending = {pool.submit(_worker_run, s) for s in todo[: workers * 2]}
                queue = iter(todo[workers * 2:])
                while pending:
                    finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for f in finished:
                        _collect(f.result(), writer, counts)
                        nxt = next(queue, None)
                        if nxt is not None:
                            pending.add(pool.submit(_worker_run, nxt))
            except BaseException:
                # Don't wait for episodes in flight (they can take many minutes): stop the workers.
                for proc in list(getattr(pool, "_processes", {}).values()):
                    proc.terminate()
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            pool.shutdown(wait=True)
    except KeyboardInterrupt:
        log.warning("interrupted: keeping the %d episodes finished so far", counts["done"])
        raise
    finally:
        writer.close()
    return counts


def _collect(result: Episode | dict, writer: EpisodeWriter, counts: dict[str, int]) -> None:
    if isinstance(result, dict):
        counts["errors"] += 1
        log.error("episode %s failed:\n%s", result["id"], result["error"])
        return
    writer.write(result)
    counts["done"] += 1
    counts["success"] += int(result.success)
    if counts["done"] % 20 == 0:
        log.info("%d episodes done, %d successful", counts["done"], counts["success"])
