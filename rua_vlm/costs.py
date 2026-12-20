"""GPU-hour and dollar projection for the whole study, from measured throughput.

`rua cost test` (step 0, ~$7) writes measurements.json; `rua cost project` turns it into a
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
    rollout_episodes_per_hour: float = 150.0  # student on a 4090 with ~8 simulator workers
    eval_episodes_per_hour: float = 150.0
    teacher_scored_turns_per_hour: float = 6000.0  # A100, prefill only, radix-cached prefixes
    sft_samples_per_hour: float = 9000.0  # A100, 2B full fine-tune, ~1.5K tokens per sample
    distill_samples_per_hour: float = 8000.0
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
    p = cfg.prices
    a100, g4090 = p.a100_80gb, p.rtx_4090
    lines: list[Line] = []

    def add(step, gpu, hours, rate):
        lines.append(Line(step, gpu, hours, hours * rate))

    add("0 cost test", "A100 + 4090", 4.0, a100 * 0.55 + g4090 * 0.45)
    sft_samples = tp.neso18k_episodes * (cfg.sft.turns_per_episode or tp.turns_per_episode) * cfg.sft.epochs
    add("1 SFT on Neso-18K", "A100", sft_samples / tp.sft_samples_per_hour, a100)
    eval_eps = cfg.eval.episodes_per_task * 10 * 3  # three benchmarks of ~500 episodes
    eval_eps_all = eval_eps * len(cfg.eval.env_seeds)
    add("2 eval SFT-only", "4090", eval_eps_all / tp.eval_episodes_per_hour, g4090)
    add("3 overlap check (200 episodes)", "4090", 200 / tp.rollout_episodes_per_hour, g4090)
    add("3 overlap scoring", "A100", 200 * min(cfg.distill.turns_per_episode or tp.turns_per_episode,
                                               tp.turns_per_episode) / tp.teacher_scored_turns_per_hour, a100)
    d = cfg.distill
    eps = d.rounds * d.episodes_per_round
    per_episode = min(d.turns_per_episode or tp.turns_per_episode, tp.turns_per_episode)
    scored_turns = eps * per_episode
    per_seed_4090 = eps / tp.rollout_episodes_per_hour
    per_seed_a100 = (scored_turns / tp.teacher_scored_turns_per_hour
                     + scored_turns * d.epochs_per_round / tp.distill_samples_per_hour)
    add(f"4 Semi-OPD rollouts x{seeds}", "4090", per_seed_4090 * seeds, g4090)
    add(f"4 Semi-OPD scoring + training x{seeds}", "A100", per_seed_a100 * seeds, a100)
    n_models = models_evaluated if models_evaluated is not None else seeds
    add(f"6 eval Semi-OPD models x{n_models}", "4090", n_models * eval_eps_all / tp.eval_episodes_per_hour, g4090)
    return lines


def render(lines: list[Line], tp: Throughput) -> str:
    out = ["| step | GPU | hours | cost |", "|---|---|---|---|"]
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
