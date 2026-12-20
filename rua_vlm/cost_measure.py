"""Turn step 0's small runs into throughput numbers for `rua cost project`."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from .costs import Throughput
from .episodes import read_metas


def _log_rate(path: str) -> float | None:
    """Samples per hour from a train_log.jsonl (first to last logged step)."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    rows = [r for r in rows if "samples_seen" in r and "time" in r]
    if len(rows) < 2 or rows[-1]["time"] <= rows[0]["time"]:
        return None
    return (rows[-1]["samples_seen"] - rows[0]["samples_seen"]) * 3600 / (rows[-1]["time"] - rows[0]["time"])


def measure(*, rollouts: str | None, rollout_wall_s: float | None, scoring: str | None,
            sft_log: str | list[str] | None, distill_log: str | None, workers: int = 8) -> Throughput:
    """`sft_log` may list several runs (e.g. with and without gradient checkpointing): the fastest
    one that finished is used, and the study should then use that setting."""
    tp = Throughput(measured_workers=workers)
    if rollouts:
        metas = list(read_metas(rollouts))
        tp.turns_per_episode = statistics.fmean(m.get("num_turns", 0) for m in metas)
        if rollout_wall_s:
            tp.rollout_episodes_per_hour = len(metas) * 3600 / rollout_wall_s
            tp.eval_episodes_per_hour = tp.rollout_episodes_per_hour
    if scoring:
        stats = json.loads(Path(scoring).read_text())
        if stats.get("wall_s"):
            tp.teacher_scored_turns_per_hour = stats["turns"] * 3600 / stats["wall_s"]
    logs = [sft_log] if isinstance(sft_log, str) else (sft_log or [])
    rates = [r for path in logs if Path(path).exists() and (r := _log_rate(path))]
    if rates:
        tp.sft_samples_per_hour = max(rates)
    if distill_log and (rate := _log_rate(distill_log)):
        tp.distill_samples_per_hour = rate
    return tp
