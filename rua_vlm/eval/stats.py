"""Success rates with 95% bootstrap intervals, grouped any way the tables need."""

from __future__ import annotations

import random
import statistics
from collections import defaultdict
from collections.abc import Iterable


def bootstrap_ci(values: list[float], *, n: int = 2000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    if not values:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    k = len(values)
    means = sorted(sum(values[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return means[int(alpha / 2 * n)], means[min(n - 1, int((1 - alpha / 2) * n))]


def clustered_bootstrap_ci(groups: dict[str, list[float]], *, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Resample whole groups (e.g. seeds or tasks), for intervals that respect correlation."""
    keys = list(groups)
    if not keys:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = []
    for _ in range(n):
        pick = [groups[keys[rng.randrange(len(keys))]] for _ in keys]
        flat = [v for g in pick for v in g]
        means.append(sum(flat) / len(flat))
    means.sort()
    return means[int(0.025 * n)], means[min(n - 1, int(0.975 * n))]


def summarize(metas: Iterable[dict], by: tuple[str, ...] = ("benchmark",)) -> list[dict]:
    """One row per group: n, success rate and CI, turns/actions/time per episode, tokens per turn."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for m in metas:
        spec = m.get("spec", {})
        key = tuple(m.get(k, spec.get(k)) for k in by)
        groups[key].append(m)
    rows = []
    for key, items in sorted(groups.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        wins = [1.0 if m.get("success") else 0.0 for m in items]
        lo, hi = bootstrap_ci(wins)
        turns = [t for m in items for t in m.get("turns", [])]
        completion = [t["completion_tokens"] for t in turns if t.get("completion_tokens") is not None]
        latency = [t["latency_s"] for t in turns if t.get("latency_s") is not None]
        rows.append({
            **dict(zip(by, key)),
            "n": len(items),
            "success": sum(wins) / len(wins),
            "ci_low": lo,
            "ci_high": hi,
            "actions_mean": statistics.fmean(m.get("num_actions", 0) for m in items),
            "turns_mean": statistics.fmean(m.get("num_turns", 0) for m in items),
            "completion_tokens_mean": statistics.fmean(completion) if completion else None,
            "latency_s_median": statistics.median(latency) if latency else None,
            "errors": sum(1 for t in turns if t.get("errors")),
        })
    return rows


def markdown_table(rows: list[dict], columns: list[str] | None = None) -> str:
    if not rows:
        return "(no episodes)"
    columns = columns or list(rows[0])

    def fmt(v):
        if isinstance(v, float):
            return f"{100 * v:.1f}%" if 0 <= v <= 1 else f"{v:.2f}"
        return "" if v is None else str(v)

    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    lines += ["| " + " | ".join(fmt(r.get(c)) for c in columns) + " |" for r in rows]
    return "\n".join(lines)
