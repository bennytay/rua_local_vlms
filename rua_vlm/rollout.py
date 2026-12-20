"""The agent loop: one episode, and many episodes in parallel simulator processes.

Every stage that plays episodes uses this: pilot demos and DAgger, Semi-OPD student rollouts,
evaluation, and the closed-loop runs on the Mac. An episode is written as an `Episode` whose
messages are the body after the task (see rua_vlm.context) and whose meta records the outcome,
per-turn timings and, under DAgger, the expert's label for every student turn.
"""

from __future__ import annotations

import logging
import random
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
from .sim.session import RobotSession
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
    beta: float = 0.0  # DAgger: probability the labeler's action is executed instead of the policy's
    seed: int = 0


def run_episode(session: RobotSession, policy: Policy, builder: PromptBuilder, tools: list[dict], *,
                episode_id: str, loop: LoopConfig | None = None, labeler: Policy | None = None,
                extra_meta: dict | None = None) -> Episode:
    loop = loop or LoopConfig()
    rng = random.Random(loop.seed)
    body: list[Message] = []
    images: list[bytes] = []
    turns: list[dict[str, Any]] = []
    labels: list[Message | None] = []
    end_reason, empty_streak = "turn_limit", 0
    start = time.perf_counter()
    sim_s = 0.0

    for _ in range(loop.max_turns):
        prompt = builder.build(session.instruction, body)
        out = policy.act(prompt, images, tools, session=session)
        label = labeler.act(prompt, images, tools, session=session) if labeler is not None else None
        executed = label if (label is not None and rng.random() < loop.beta) else out
        message = dict(executed.message)
        body.append(message)
        turns.append({"policy": labeler.name if executed is label else policy.name, **out.stats()})
        labels.append(label.message if label is not None else None)

        calls = message.get("tool_calls", [])[:MAX_CALLS_PER_TURN]
        if not calls:
            empty_streak += 1
            if empty_streak >= MAX_CONSECUTIVE_EMPTY or not executed.errors:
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
            if result is None:
                content = [{"type": "text", "text": error}]
            else:
                content = result.content(len(images))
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
    if labeler is not None:
        meta["labeler"] = labeler.name
        meta["beta"] = loop.beta
        meta["labels"] = labels
    return Episode(id=episode_id, messages=body, images=images, meta=meta)


# --- many episodes ---------------------------------------------------------------------------


@dataclass
class RolloutJob:
    """Everything a worker process needs, as plain data."""

    policy: str  # rua_vlm.policies.make_policy spec
    model: str  # checkpoint whose chat template renders prompts
    context: ContextConfig
    tools: str = "compact"
    labeler: str | None = None
    beta: float = 0.0
    temperature: float = 1.0
    top_p: float = 0.95
    max_new_tokens: int = 512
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
    _WORKER["labeler"] = (make_policy(job.labeler, model=job.model, sampling=sampling) if job.labeler else None)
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
                               loop=LoopConfig(max_turns=job.max_turns, beta=job.beta, seed=spec.seed),
                               labeler=_WORKER["labeler"], extra_meta={**job.extra_meta, "spec": spec.to_dict()})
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
             shard_size: int = 100) -> dict[str, int]:
    """Play `specs` with `workers` simulator processes, appending to `output`; resumes."""
    writer = EpisodeWriter(output, shard_size=shard_size)
    todo = [s for s in specs if s.id not in writer.done_ids]
    counts = {"done": len(specs) - len(todo), "success": 0, "errors": 0}
    log.info("%d episodes to play (%d already done)", len(todo), counts["done"])
    if workers <= 1:
        _worker_init(job)
        results = (_worker_run(s) for s in todo)
        for r in results:
            _collect(r, writer, counts)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init, initargs=(job,)) as pool:
            pending = {pool.submit(_worker_run, s) for s in todo[: workers * 2]}
            queue = iter(todo[workers * 2:])
            while pending:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for f in finished:
                    _collect(f.result(), writer, counts)
                    nxt = next(queue, None)
                    if nxt is not None:
                        pending.add(pool.submit(_worker_run, nxt))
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
