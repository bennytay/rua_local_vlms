"""The results tables, and what the plan says to do about them.

Layout on disk: runs/eval/<model label>/{black,held_out_colour}/part-*.parquet, written by `rua eval`.
"""

from __future__ import annotations

from pathlib import Path

from ..episodes import read_episodes
from .stats import Tally, paired_difference, wilson

SPLITS = ("black", "held_out_colour")
CLOSE_ENOUGH = 0.05  # the plan's bar: SFT within 5 points of the teacher is a finished project
BARELY_WORKS = 0.05


def tally(directory: Path) -> Tally:
    out = Tally()
    if directory.is_dir() and any(directory.glob("*.parquet")):
        for episode in read_episodes(directory, with_images=False):
            out.add(episode)
    return out


def collect(root: str | Path) -> dict[str, dict[str, Tally]]:
    return {d.name: {split: tally(d / split) for split in SPLITS} for d in sorted(Path(root).iterdir()) if d.is_dir()}


def report(root: str | Path, *, teacher: str = "teacher", student: str = "sft") -> str:
    results = collect(root)
    parts = [_summary(results), _tasks(results)]
    if teacher in results and student in results and results[teacher]["black"].n and results[student]["black"].n:
        parts.append(verdict(results[teacher]["black"], results[student]["black"]))
    return "\n\n".join(parts)


def _rate(t: Tally) -> str:
    if not t.n:
        return ""
    low, high = wilson(t.successes, t.n)
    return f"{t.rate:.1%} [{low:.0%}, {high:.0%}] ({t.successes}/{t.n})"


def _summary(results: dict[str, dict[str, Tally]]) -> str:
    rows = []
    for label, splits in results.items():
        t = splits["black"]
        ends = ", ".join(f"{k} {v}" for k, v in t.ends.most_common() if k != "success")
        rows.append([label, _rate(t), _rate(splits["held_out_colour"]),
                     f"{t.script_errors / t.scripts:.1%} of {t.scripts}" if t.scripts else "",
                     f"{t.no_script / t.turns:.1%}" if t.turns else "", f"{t.turns / t.n:.1f}" if t.n else "",
                     f"{t.reply_tokens / t.turns:.0f}" if t.turns else "", ends])
    return table(["model", "success (black bowl)", "success (colour never trained on)", "scripts that failed",
                  "replies without a script", "replies per run", "tokens per reply", "how failures ended"], rows)


def _tasks(results: dict[str, dict[str, Tally]]) -> str:
    tasks = sorted({t for splits in results.values() for t in splits["black"].by_task})
    rows = [[f"task {t}", *(f"{sum(wins)}/{len(wins)}" if (wins := splits["black"].by_task.get(t)) else ""
                            for splits in results.values())] for t in tasks]
    return table(["", *results], rows)


def verdict(teacher: Tally, student: Tally) -> str:
    gap, low, high = paired_difference(teacher.outcomes, student.outcomes)
    line = f"Teacher minus student: {gap * 100:+.1f} points, 95% interval {low * 100:+.1f} to {high * 100:+.1f}. "
    if student.rate <= BARELY_WORKS:
        return line + "The student barely solves anything: check the data and format before spending more, or try the 4B."
    if gap <= CLOSE_ENOUGH:
        return line + "Within 5 points: stop here, SFT was enough."
    if low <= CLOSE_ENOUGH:
        return line + "Behind, but too close to call: raise eval.per_task to 20 and run the tests again, which adds 100 each."
    return line + "Clearly behind but solving some: run one Semi-OPD round and test again."


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(r) + " |" for r in lines)
