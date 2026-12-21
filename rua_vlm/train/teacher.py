"""Teacher scoring for Semi-OPD: Neso-27B's top-k next-token distribution on the student's tokens.

For each student rollout turn we build the teacher's own context (Codex prefix + Neso's task
message + the episode so far, with every image, as Neso-27B was trained), append the student's
sampled text verbatim, and ask the teacher for top-k log-probabilities at each of those tokens.
That is prefill only: no generation, `max_new_tokens=1`. Turns of one episode share their prefix,
so SGLang's radix cache makes turn t+1 cost little more than its new tokens. Episodes are scored
concurrently (`concurrency` requests in flight, so the server can batch them) while each episode's
turns go in order, which keeps those prefix-cache hits.

Output: scored sample shards (rua_vlm.data.samples) whose `teacher` field holds the arrays the
distillation loss needs. Token alignment between teacher and student is checked downstream.

Backends: `SGLangScorer` (the A100 machine) and `HFScorer` (reference implementation, tests).
"""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..chat import Message
from ..context import ContextBuilder
from ..data.samples import Sample, dataset_rollout_samples, rollout_samples, write_samples
from ..episodes import Episode, read_episodes
from ..render import PromptRenderer, image_list, raw_target

log = logging.getLogger(__name__)

NESO_TASK_TEMPLATE = ("Connect to the configured MCP server `robot` and use its tools to control the robot "
                      "and complete this task:\n{task}")


# --- the teacher's context ---------------------------------------------------------------------

@dataclass
class TeacherContext:
    """How Neso-27B saw an episode: Codex prefix, Neso's task message, full history, Neso tools."""

    prefix: list[Message]
    task_template: str
    tools: list[dict]
    tool_prefix: str = ""  # Codex MCP namespace, re-added to tool names (e.g. "mcp__robot__")
    window: ContextBuilder | None = None  # None = full history (default)

    @classmethod
    def load(cls, prefix_file: str | Path | None, *, window: ContextBuilder | None = None) -> TeacherContext:
        from ..tools import neso_tools

        prefix, template, tool_prefix = [], NESO_TASK_TEMPLATE, ""
        if prefix_file and Path(prefix_file).exists():
            data = json.loads(Path(prefix_file).read_text())
            prefix = data.get("messages", [])
            tool_prefix = data.get("tool_prefix", "")
            task_message, instruction = data.get("task_message"), data.get("instruction")
            if task_message and instruction and instruction in task_message:
                template = task_message.replace(instruction, "{task}")
        tools = neso_tools()
        for t in tools:
            t["function"]["name"] = tool_prefix + t["function"]["name"]
        return cls(prefix, template, tools, tool_prefix, window)

    def build(self, instruction: str, body: list[Message]) -> list[Message]:
        """Same interface as ContextBuilder.build, so Neso-27B can play episodes in our loop."""
        return self.messages(instruction, body)

    def messages(self, instruction: str, body: list[Message]) -> list[Message]:
        if self.window is not None:
            history = self.window.build(instruction, body)[2:]
        else:
            history = [{k: v for k, v in m.items() if k != "raw"} for m in body]
        if self.tool_prefix:
            history = [_prefix_tools(m, self.tool_prefix) for m in history]
        return [*self.prefix, {"role": "user", "content": self.task_template.format(task=instruction)}, *history]


def _prefix_tools(message: Message, prefix: str) -> Message:
    if message.get("role") == "assistant" and message.get("tool_calls"):
        message = dict(message)
        message["tool_calls"] = [{**c, "function": {**c["function"], "name": prefix + c["function"]["name"]}}
                                 for c in message["tool_calls"]]
    elif message.get("role") == "tool" and message.get("name"):
        message = {**message, "name": prefix + message["name"]}
    return message


# --- scorers -----------------------------------------------------------------------------------

def qwen_image_tokens(width: int, height: int, *, patch: int = 16, merge: int = 2,
                      min_pixels: int = 65536, max_pixels: int = 16777216) -> int:
    """Image tokens a Qwen-VL processor emits for one image (its smart_resize, then patch merge)."""
    factor = patch * merge
    h, w = max(factor, round(height / factor) * factor), max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h, w = math.floor(height / beta / factor) * factor, math.floor(width / beta / factor) * factor
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return (h // patch) * (w // patch) // (merge * merge)


@dataclass
class Scored:
    target_ids: np.ndarray  # [T]
    topk_ids: np.ndarray  # [T, k]
    topk_logps: np.ndarray  # [T, k]
    token_logps: np.ndarray  # [T] teacher log-prob of the student's own token
    prompt_tokens: int = 0  # server-side: tokens in the request, and how many came from its prefix cache
    cached_tokens: int = 0

    def as_dict(self) -> dict:
        return {"target_ids": self.target_ids, "topk_ids": self.topk_ids, "topk_logps": self.topk_logps,
                "token_logps": self.token_logps}


class SGLangScorer:
    """Prefill-only scoring through SGLang's `/generate` with input log-probs."""

    def __init__(self, url: str, renderer: PromptRenderer, *, top_k: int = 32, margin: int = 32,
                 timeout: float = 900.0):
        import httpx

        self.url = url.rstrip("/")
        self.renderer = renderer
        self.k = top_k
        self.margin = margin
        self.client = httpx.Client(timeout=timeout, limits=httpx.Limits(max_connections=64))
        self._tok_lock = threading.Lock()  # fast tokenizers are not safe to share across threads

    def _tokenize(self, prompt: str, target: str) -> tuple[list[int], int]:
        """(target token ids, total text tokens) with one pass over prompt+target."""
        tok = self.renderer.tokenizer
        with self._tok_lock:
            head = tok(prompt, add_special_tokens=False)["input_ids"]
            full = tok(prompt + target, add_special_tokens=False)["input_ids"]
        if full[: len(head)] != head:
            raise ValueError("teacher tokenization of prompt is not a prefix of prompt+target")
        return full[len(head):], len(full)

    def score(self, prompt: str, target: str, images: list[bytes]) -> Scored:
        from PIL import Image

        ids, n_text = self._tokenize(prompt, target)
        extra = sum(qwen_image_tokens(*Image.open(io.BytesIO(b)).size) - 1 for b in images)
        start = max(0, n_text + extra - len(ids) - self.margin)
        body = {
            "text": prompt + target,
            "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
            "return_logprob": True, "logprob_start_len": start, "top_logprobs_num": self.k,
        }
        if images:
            body["image_data"] = ["data:image/png;base64," + base64.b64encode(b).decode() for b in images]
        r = self.client.post(self.url + "/generate", json=body)
        r.raise_for_status()
        meta = r.json()["meta_info"]
        token_lp, top_lp = meta["input_token_logprobs"], meta["input_top_logprobs"]
        n = len(ids)
        if len(token_lp) < n or [int(t[1]) for t in token_lp[-n:]] != ids:
            raise ValueError("teacher log-probs do not line up with the target tokens; raise --margin")
        top = top_lp[-n:]
        return Scored(
            target_ids=np.asarray(ids, dtype=np.int64),
            topk_ids=np.asarray([[int(e[1]) for e in row] for row in top], dtype=np.int64),
            topk_logps=np.asarray([[float(e[0]) for e in row] for row in top], dtype=np.float32),
            token_logps=np.asarray([float(t[0]) for t in token_lp[-n:]], dtype=np.float32),
            prompt_tokens=int(meta.get("prompt_tokens") or 0), cached_tokens=int(meta.get("cached_tokens") or 0),
        )


class HFScorer:
    """Same output with a local transformers model (reference; fine for small models and tests)."""

    def __init__(self, model, processor, *, top_k: int = 32):
        self.model, self.processor, self.k = model, processor, top_k

    def score(self, prompt: str, target: str, images: list[bytes]) -> Scored:
        import torch
        from PIL import Image

        pil = [Image.open(io.BytesIO(b)).convert("RGB") for b in images]
        kwargs = {"images": pil} if pil else {}
        full = self.processor(text=[prompt + target], return_tensors="pt", **kwargs)
        head = self.processor(text=[prompt], return_tensors="pt", **kwargs)["input_ids"][0]
        ids = full["input_ids"][0]
        if not torch.equal(ids[: len(head)], head):
            raise ValueError("teacher tokenization of prompt is not a prefix of prompt+target")
        n = len(ids) - len(head)
        device = next(self.model.parameters()).device
        with torch.no_grad():
            logits = self.model(**{k: v.to(device) for k, v in full.items()}, logits_to_keep=n + 1).logits[0, :-1]
        logp = torch.log_softmax(logits.float(), dim=-1)
        top = logp.topk(self.k, dim=-1)
        target_ids = ids[len(head):].to(device)
        return Scored(
            target_ids=target_ids.cpu().numpy(),
            topk_ids=top.indices.cpu().numpy(),
            topk_logps=top.values.cpu().numpy(),
            token_logps=logp.gather(-1, target_ids[:, None])[:, 0].cpu().numpy(),
        )


# --- the scoring job -----------------------------------------------------------------------------

def select_episodes(episodes: list[Episode], success_fraction: float, seed: int) -> list[Episode]:
    """All failures, plus `success_fraction` of successes (Apple: teacher signal on successes is
    mostly noise; trial 0.3 in the overlap step, keep it only if it doesn't hurt)."""
    rng = random.Random(seed)
    return [e for e in episodes if not e.success or rng.random() < success_fraction]


def score_rollouts(episodes_dir: str, output: str, *, scorer, teacher_renderer: PromptRenderer,
                   teacher: TeacherContext, student_builder: ContextBuilder, success_fraction: float = 1.0,
                   seed: int = 0, limit: int | None = None, skip: int = 0, turns_per_episode: int = 0,
                   concurrency: int = 1, dataset_targets=None) -> dict:
    """Score the chosen turns of the selected rollouts and write scored sample shards.

    `concurrency` episodes are in flight at once (1 for HFScorer). Each episode's turns go in order so
    each extends the previous one's cached prefix; but the server's prefix cache must hold every
    in-flight episode's history (tens of thousands of tokens each, as the teacher sees full history),
    so too many episodes in flight evict each other and every turn re-prefills its whole history.
    `prompt_tokens` / `cached_tokens` in the stats show which regime a run was in.
    """
    episodes = list(read_episodes(episodes_dir))[skip:None if limit is None else skip + limit]
    chosen = select_episodes(episodes, success_fraction, seed)
    rng = random.Random(seed)
    # Turn choice is fixed up front, so results don't depend on thread timing.
    plan = []
    for e in chosen:
        # dataset_targets: (student renderer, tools) to score dataset episodes, which have no sampled text
        found = (rollout_samples(e, student_builder) if dataset_targets is None
                 else dataset_rollout_samples(e, student_builder, *dataset_targets))
        by_turn = {s.turn: s for s in found}
        turns = sorted(by_turn)
        if 0 < turns_per_episode < len(turns):
            turns = sorted(rng.sample(turns, turns_per_episode))
        plan.append((e, [by_turn[t] for t in turns]))
    stats = {"episodes": len(chosen), "turns": 0, "failed": 0, "target_tokens": 0, "concurrency": concurrency,
             "prompt_tokens": 0, "cached_tokens": 0}
    lock = threading.Lock()
    start = time.perf_counter()

    def score_episode(item) -> list[Sample]:
        e, samples = item
        out = []
        for sample in samples:  # in order: each turn extends the previous turn's cached prefix
            messages = teacher.messages(e.instruction, e.messages[:sample.turn])
            prompt_text = teacher_renderer.render(messages, teacher.tools, add_generation_prompt=True)
            target = raw_target(sample.target_text, teacher_renderer.eos_text)
            try:
                s = scorer.score(prompt_text, target, image_list(messages, e.images))
            except Exception as exc:  # noqa: BLE001 - count and continue; a few odd turns are expected
                with lock:
                    stats["failed"] += 1
                log.warning("score %s failed: %s", sample.key, exc)
                continue
            with lock:
                stats["turns"] += 1
                stats["target_tokens"] += len(s.target_ids)
                stats["prompt_tokens"] += s.prompt_tokens
                stats["cached_tokens"] += s.cached_tokens
            out.append(Sample(sample.episode_id, sample.turn, sample.prompt, sample.images,
                              target_text=sample.target_text, meta=sample.meta, teacher=s.as_dict()))
        return out

    def scored_samples():
        if concurrency <= 1:
            for item in plan:
                yield from score_episode(item)
            return
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for done in pool.map(score_episode, plan):
                yield from done

    write_samples(scored_samples(), output, seed=seed, prefix="scored")
    stats["wall_s"] = time.perf_counter() - start
    if stats["prompt_tokens"]:
        stats["cache_hit_rate"] = stats["cached_tokens"] / stats["prompt_tokens"]
    return stats
