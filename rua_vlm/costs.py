"""Hours and dollars for the whole study, from the speeds measured in the one-task run-through.

`rua cost measure` reads the run-through's outputs and writes the speeds; `rua cost project` turns
them into a table with the config's prices. A speed missing from that file falls back to the default
below, and the table names it.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import StudyConfig
from .data.samples import count_samples
from .episodes import read_metas
from .tasks import NUM_TASKS


@dataclass
class Speeds:
    """Defaults: the trial and early check on A100s, 2026-12-22 and 23, except those marked as guesses."""

    teacher_episodes_per_hour: float = 290.0
    student_episodes_per_hour: float = 119.0  # a student that keeps failing; a good one needs fewer replies
    sft_samples_per_hour: float = 1800.0  # guess: 2,100 single replies an hour, scaled to whole runs
    scored_turns_per_hour: float = 3584.0
    distill_samples_per_hour: float = 1500.0  # guess: the trial's training stopped before it logged a speed
    sft_samples_per_teacher_run: float = 1.0
    turns_per_practice_run: float = 12.0  # guess: between the teacher's 6 and the barely trained student's 47

    @classmethod
    def load(cls, path: str | Path | None) -> tuple[Speeds, list[str]]:
        """(speeds, names of those that were measured)."""
        if path and Path(path).exists():
            data = json.loads(Path(path).read_text())
            return cls(**data), list(data)
        return cls(), []


@dataclass
class Line:
    step: str
    machine: str
    hours: float
    dollars: float


def project(cfg: StudyConfig, s: Speeds) -> tuple[list[Line], list[Line]]:
    """(steps up to the SFT result, the optional Semi-OPD round)."""
    p = cfg.prices

    def line(step: str, machine: str, hours: float, *, start: bool = True) -> Line:
        hours += p.setup_hours if start else 0.0
        return Line(step, machine, hours, hours * (p.gpu_per_hour if machine == "gpu" else p.sim_per_hour))

    runs = cfg.collect.per_task * (NUM_TASKS - len(cfg.collect.leave_out))
    attempts = (cfg.eval.per_task + cfg.eval.held_out_colour_per_task) * NUM_TASKS
    student_attempts = attempts + min(cfg.eval.per_task, cfg.eval.untrained_per_task) * NUM_TASKS
    practice = cfg.distill.per_task * NUM_TASKS
    turns = practice * s.turns_per_practice_run
    sft = [
        line(f"{runs} teacher runs", "gpu", runs / s.teacher_episodes_per_hour),
        line(f"test the 27B ({attempts} attempts)", "gpu", attempts / s.teacher_episodes_per_hour, start=False),
        line("SFT", "gpu", runs * s.sft_samples_per_teacher_run * cfg.sft.epochs / s.sft_samples_per_hour, start=False),
        line(f"test the untrained and the SFT 2B ({student_attempts} attempts)", "sim",
             student_attempts / s.student_episodes_per_hour),
    ]
    semi_opd = [
        line(f"{practice} practice runs", "sim", practice / s.student_episodes_per_hour),
        line("teacher scoring and training", "gpu",
             turns / s.scored_turns_per_hour + turns * cfg.distill.epochs / s.distill_samples_per_hour),
        line(f"test the Semi-OPD 2B ({attempts} attempts)", "sim", attempts / s.student_episodes_per_hour),
    ]
    return sft, semi_opd


def render(cfg: StudyConfig, speeds: Speeds, measured: list[str]) -> str:
    out = ["| step | machine | hours | cost |", "|---|---|---|---|"]
    names = {"gpu": cfg.prices.gpu_machine, "sim": cfg.prices.sim_machine}
    for title, lines in zip(("to the SFT result", "optional Semi-OPD round"), project(cfg, speeds)):
        out += [f"| {ln.step} | {names[ln.machine]} | {ln.hours:.1f} | ${ln.dollars:.0f} |" for ln in lines]
        out.append(f"| **{title}** | | **{sum(ln.hours for ln in lines):.1f}** | **${sum(ln.dollars for ln in lines):.0f}** |")
    defaults = [k for k in asdict(speeds) if k not in measured]
    out.append(f"\nPrices: {cfg.prices.provider}. " + ("All speeds were measured." if not defaults else
                                                       f"Defaults, not measured in this run: {', '.join(defaults)}."))
    return "\n".join(out)


def measure(cfg: StudyConfig) -> dict[str, float]:
    """The speeds that can be read from the outputs of the steps run so far with this config."""
    return dict(_measure(cfg))


def _measure(cfg: StudyConfig) -> Iterator[tuple[str, float]]:
    if metas := _metas(cfg.collect.output):
        yield "teacher_episodes_per_hour", _episodes_per_hour(metas, cfg.play.workers)
        if _has_shards(cfg.sft.samples):
            yield "sft_samples_per_teacher_run", count_samples(cfg.sft.samples) / len(metas)
    if metas := _metas(cfg.distill.practice):
        yield "student_episodes_per_hour", _episodes_per_hour(metas, cfg.play.workers)
    stats_file = Path(cfg.distill.scored) / "scoring_stats.json"
    if stats_file.exists():
        stats = json.loads(stats_file.read_text())
        yield "scored_turns_per_hour", stats["turns"] * 3600 / stats["wall_s"]
        yield "turns_per_practice_run", stats["turns"] / stats["episodes"]
    for name, output in (("sft", cfg.sft.output), ("distill", cfg.distill.output)):
        if rate := _samples_per_hour(Path(output) / "train_log.jsonl"):
            yield f"{name}_samples_per_hour", rate


def _has_shards(directory: str) -> bool:
    return any(Path(directory).glob("*.parquet"))


def _metas(directory: str) -> list[dict]:
    return list(read_metas(directory)) if _has_shards(directory) else []


def _episodes_per_hour(metas: list[dict], workers: int) -> float:
    return workers * 3600 / statistics.fmean(m["seconds"] for m in metas)


def _samples_per_hour(log: Path) -> float | None:
    rows = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    if len(rows) < 2 or rows[-1]["time"] <= rows[0]["time"]:
        return None
    return (rows[-1]["samples_seen"] - rows[0]["samples_seen"]) * 3600 / (rows[-1]["time"] - rows[0]["time"])
