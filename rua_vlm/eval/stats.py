"""Success rates and script errors, with 95% intervals."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field

from ..episodes import Episode


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a rate; sensible at 0% and 100%, where the untrained 2B and the 27B may land."""
    if n == 0:
        return (0.0, 1.0)
    p = successes / n
    centre, spread = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - spread) / (1 + z * z / n)), min(1.0, (centre + spread) / (1 + z * z / n))


def paired_difference(a: dict[str, bool], b: dict[str, bool], z: float = 1.96) -> tuple[float, float, float]:
    """(a - b, low, high) in success rate over the episodes both played. Every model gets the same
    starts, so pairing them gives a tighter interval than comparing two separate rates."""
    shared = sorted(a.keys() & b.keys())
    if not shared:
        raise ValueError("the two runs share no episodes")
    diffs = [int(a[k]) - int(b[k]) for k in shared]
    n = len(diffs)
    mean = sum(diffs) / n
    variance = sum((d - mean) ** 2 for d in diffs) / max(1, n - 1)
    spread = z * math.sqrt(variance / n)
    return mean, mean - spread, mean + spread


@dataclass
class Tally:
    """One model on one set of episodes."""

    outcomes: dict[str, bool] = field(default_factory=dict)
    by_task: dict[int, list[bool]] = field(default_factory=dict)
    ends: Counter = field(default_factory=Counter)
    scripts: int = 0
    script_errors: int = 0
    no_script: int = 0  # replies without a runnable script
    turns: int = 0
    reply_tokens: int = 0

    def add(self, episode: Episode) -> None:
        self.outcomes[episode.id] = episode.success
        self.by_task.setdefault(episode.meta["spec"]["task"], []).append(episode.success)
        self.ends["success" if episode.success else episode.meta["end"]] += 1
        self.turns += len(episode.turns)
        for turn in episode.turns:
            self.reply_tokens += turn.completion_tokens or 0
            if turn.code is not None:
                self.scripts += 1
                self.script_errors += turn.error is not None
            elif turn.calls != ["finish"]:
                self.no_script += 1

    @property
    def n(self) -> int:
        return len(self.outcomes)

    @property
    def successes(self) -> int:
        return sum(self.outcomes.values())

    @property
    def rate(self) -> float:
        return self.successes / self.n if self.n else 0.0
