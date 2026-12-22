"""How long the prompts and replies are, to set `max_seq_len` and `max_new_tokens` from data."""

from __future__ import annotations

import numpy as np

from ..episodes import Episode


def lengths(episodes: list[Episode]) -> dict[str, dict[str, float]]:
    turns = [t for e in episodes for t in e.turns if t.prompt_tokens is not None]
    if not turns:
        raise ValueError("these episodes have no token counts (only served models report them)")
    columns = {
        "prompt tokens": [t.prompt_tokens for t in turns],
        "reply tokens": [t.completion_tokens for t in turns],
        "prompt + reply tokens": [t.prompt_tokens + t.completion_tokens for t in turns],
        "images per prompt": [len(t.images) for t in turns],
        "replies per run": [len(e.turns) for e in episodes],
    }
    return {name: {"median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
                   "p99": float(np.percentile(v, 99)), "max": float(max(v))} for name, v in columns.items()}


def cut_off_share(episodes: list[Episode]) -> float:
    turns = [t for e in episodes for t in e.turns]
    return sum(t.finish_reason == "length" for t in turns) / max(1, len(turns))
