"""Teacher scoring for Semi-OPD: Fast-RUA-27B's top-k next-token distribution on the student's replies.

For every turn of a practice run the teacher reads the same prompt the student had, followed by what
the student wrote, and reports its top-k log-probabilities at each of those tokens. That is prefill
only, no generation. Turns of one episode share most of their prompt, so SGLang's prefix cache makes
each turn cost little more than its new tokens; an episode's turns therefore go in order, while
several episodes are in flight at once so the server can batch them.

Output: sample shards (rua_vlm.data.samples) whose `teacher` field holds what the loss needs.
"""

from __future__ import annotations

import io
import logging
import math
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

import numpy as np

from ..data.samples import Sample, join_turns, rollout_samples, write_samples
from ..episodes import Episode, read_episodes
from ..render import PromptRenderer, image_data_uri

log = logging.getLogger(__name__)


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
            alone = tok(target, add_special_tokens=False)["input_ids"]
        if full[: len(head)] != head:
            raise ValueError("teacher tokenization of prompt is not a prefix of prompt+target")
        if full[len(head):] != alone:  # training could not line the scores up, and would lose the whole run
            raise ValueError("the reply has other tokens after the prompt than on its own")
        return alone, len(full)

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
            body["image_data"] = [image_data_uri(b) for b in images]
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
        head = self.processor(text=[prompt], return_tensors="pt", **kwargs)
        ids = self.processor.tokenizer(target, add_special_tokens=False, return_tensors="pt")["input_ids"]
        full = {**head, "input_ids": torch.cat([head["input_ids"], ids], dim=1)}
        full["attention_mask"] = torch.ones_like(full["input_ids"])
        if "mm_token_type_ids" in head:
            full["mm_token_type_ids"] = torch.cat([head["mm_token_type_ids"], torch.zeros_like(ids)], dim=1)
        ids = ids[0]
        n = len(ids)
        device = next(self.model.parameters()).device
        with torch.no_grad():
            logits = self.model(**{k: v.to(device) for k, v in full.items()}, logits_to_keep=n + 1).logits[0, :-1]
        logp = torch.log_softmax(logits.float(), dim=-1)
        top = logp.topk(self.k, dim=-1)
        target_ids = ids.to(device)
        return Scored(
            target_ids=target_ids.cpu().numpy(),
            topk_ids=top.indices.cpu().numpy(),
            topk_logps=top.values.cpu().numpy(),
            token_logps=logp.gather(-1, target_ids[:, None])[:, 0].cpu().numpy(),
        )


# --- the scoring job -----------------------------------------------------------------------------

def score_rollouts(episodes_dir: str, output: str, *, scorer, concurrency: int = 1, seed: int = 0,
                   max_tokens: int | None = None) -> dict:
    """Score the practice runs' turns, up to `max_tokens` long, and write scored sample shards.

    A student that is stuck fills its history with failed scripts, so its late turns can be longer than
    training accepts. They are dropped here, before the teacher spends GPU time on them.

    The server's prefix cache must hold the history of all `concurrency` episodes; with too many they
    evict each other and every turn is prefilled from scratch. `cache_hit_rate` shows which it was.
    """
    episodes = list(read_episodes(episodes_dir))
    stats = {"episodes": len(episodes), "turns": 0, "failed": 0, "target_tokens": 0, "concurrency": concurrency,
             "prompt_tokens": 0, "cached_tokens": 0, "dropped": Counter()}
    lock = threading.Lock()
    start = time.perf_counter()

    def score_episode(episode: Episode) -> list[Sample]:
        out, dropped = [], Counter()
        for sample in rollout_samples(episode, max_tokens=max_tokens, dropped=dropped):  # in order: each turn extends the last one's cached prefix
            try:
                s = scorer.score(sample.prompt, sample.target, sample.images)
            except Exception as exc:  # noqa: BLE001 - counted; `rua score` fails if there are many
                with lock:
                    stats["failed"] += 1
                log.warning("scoring %s failed: %s", sample.key, exc)
                continue
            with lock:
                stats["turns"] += 1
                stats["target_tokens"] += len(s.target_ids)
                stats["prompt_tokens"] += s.prompt_tokens
                stats["cached_tokens"] += s.cached_tokens
            out.append(replace(sample, teacher=s.as_dict()))
        with lock:
            stats["dropped"].update(dropped)
        return list(join_turns(out))

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        stats["samples"] = write_samples((s for scored in pool.map(score_episode, episodes) for s in scored), output, seed=seed,
                                         prefix="scored")
    stats["wall_s"] = time.perf_counter() - start
    if stats["prompt_tokens"]:
        stats["cache_hit_rate"] = stats["cached_tokens"] / stats["prompt_tokens"]
    return stats


def scoring_problem(stats: dict, *, max_failed_fraction: float = 0.05) -> str | None:
    """Why a scoring run can't be used, or None. A dead or out-of-memory teacher shows up as failed turns."""
    tried = stats["turns"] + stats["failed"]
    if not stats["turns"]:
        return f"none of {tried} turns was scored"
    if stats["failed"] / tried > max_failed_fraction:
        return f"{stats['failed']} of {tried} turns failed (limit {max_failed_fraction:.0%})"
    return None
