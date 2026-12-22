"""GPU-hour and dollar projection for the whole study, from measured throughput.

Step 0 (infra/steps/cost_test.sh) writes measurements.json; `rua cost project` turns it into a
per-step table with the study config's prices. Until step 0 has run, the defaults below are the
plan's estimates, and the table says so.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import StudyConfig


@dataclass
class Throughput:
    measured: bool = False
    # Simulator throughput, measured with `measured_workers` processes; scaled linearly to the sim
    # machine's core count (LIBERO stepping and rendering are CPU-bound; the 2B student is not).
    rollout_episodes_per_hour: float = 150.0
    eval_episodes_per_hour: float = 150.0
    measured_workers: int = 8
    teacher_scored_turns_per_hour: float = 6000.0  # A100, prefill only, radix-cached prefixes
    sft_samples_per_hour: float = 9000.0  # A100, 2B full fine-tune, before step 0 measured it
    distill_samples_per_hour: float = 8000.0
    scoring_concurrency: int | None = None  # the scoring concurrency that gave teacher_scored_turns_per_hour
    turns_per_episode: float = 40.0
    neso18k_episodes: int = 18249

    @classmethod
    def load(cls, path: str | Path | None) -> Throughput:
        if path and Path(path).exists():
            return cls(**{**json.loads(Path(path).read_text()), "measured": True})
        return cls()


@dataclass
class Line:
    step: str
    gpu: str
    hours: float
    dollars: float


def project(cfg: StudyConfig, tp: Throughput, *, seeds: int = 3, models_evaluated: int | None = None) -> list[Line]:
    """Per-step hours and dollars, following the step scripts (lockstep seeds, few machine starts)."""
    p = cfg.prices
    GPU, SIM, CPU = p.gpu_machine, p.sim_machine, p.cpu_machine
    scale = p.sim_cores / tp.measured_workers
    roll_rate, eval_rate = tp.rollout_episodes_per_hour * scale, tp.eval_episodes_per_hour * scale
    lines: list[Line] = []

    def add(step, machine, hours, rate, starts=1):
        hours += starts * p.setup_hours
        lines.append(Line(step, machine, hours, hours * rate))

    d = cfg.distill
    add("0 cost test", GPU, 4.0, p.gpu_per_hour)
    add("1a download + convert Neso-18K", CPU, 2.0, p.cpu_per_hour)
    sft_samples = tp.neso18k_episodes * (cfg.sft.turns_per_episode or tp.turns_per_episode) * cfg.sft.epochs
    add("1b SFT on Neso-18K", GPU, sft_samples / tp.sft_samples_per_hour, p.gpu_per_hour)
    eval_eps = cfg.eval.episodes_per_task * 10 * 3 * len(cfg.eval.env_seeds)  # 3 benchmarks x ~500 x env seeds
    add("2 eval SFT-only", SIM, eval_eps / eval_rate, p.sim_per_hour)
    per_episode = min(d.turns_per_episode or tp.turns_per_episode, tp.turns_per_episode)
    scored_turns = d.rounds * d.episodes_per_round * per_episode * d.success_fraction_cost()
    trained = d.rounds * d.episodes_per_round * per_episode * d.success_fraction_cost() * d.epochs_per_round
    add(f"3-4 Semi-OPD rollouts, {seeds} seeds x {d.rounds} rounds", SIM,
        seeds * d.rounds * d.episodes_per_round / roll_rate, p.sim_per_hour, starts=d.rounds)
    add(f"3-4 teacher scoring + training, {seeds} seeds x {d.rounds} rounds", GPU,
        seeds * (scored_turns / tp.teacher_scored_turns_per_hour + trained / tp.distill_samples_per_hour),
        p.gpu_per_hour, starts=d.rounds)
    n_models = models_evaluated if models_evaluated is not None else seeds
    add(f"5 eval Semi-OPD models x{n_models}", SIM, n_models * eval_eps / eval_rate, p.sim_per_hour)
    return lines


def render(lines: list[Line], tp: Throughput) -> str:
    out = ["| step | machine | hours | cost |", "|---|---|---|---|"]
    out += [f"| {ln.step} | {ln.gpu} | {ln.hours:.1f} | ${ln.dollars:.0f} |" for ln in lines]
    total = sum(ln.dollars for ln in lines)
    out.append(f"| **total** | | {sum(ln.hours for ln in lines):.1f} | **${total:.0f}** |")
    note = "measured in step 0" if tp.measured else "ESTIMATES: step 0 has not been run yet"
    out.append(f"\nThroughput: {note}.")
    return "\n".join(out)


def save_measurements(tp: Throughput, path: str | Path) -> None:
    data = asdict(tp)
    data.pop("measured")
    Path(path).write_text(json.dumps(data, indent=2))
