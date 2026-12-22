"""Which episodes the study plays: ten LIBERO-Spatial tasks, their starts, and the bowl's colour.

Every task is "pick up the black bowl <somewhere> and place it on the plate".

| starts     | seeds                          | used for                                     |
|------------|--------------------------------|----------------------------------------------|
| evaluation | 0..49 (LIBERO's stored starts) | testing only                                 |
| training   | 1,000,000 and up               | teacher runs and student practice runs; the  |
|            |                                | simulator places the objects afresh          |

Some training runs recolour both bowls and say so in the instruction. `HELD_OUT_COLOUR` never appears
in training, so testing on it shows whether the student learned "the bowl" or "the black bowl".
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass

SUITE = "libero_spatial"
NUM_TASKS = 10
EVAL_STARTS = 50
TRAIN_SEED_BASE = 1_000_000

BLACK = "black"  # LIBERO's own bowl, texture untouched
COLOURS: dict[str, tuple[float, float, float]] = {  # RGB of the recoloured bowls
    "red": (0.75, 0.08, 0.08),
    "blue": (0.08, 0.20, 0.75),
    "yellow": (0.90, 0.75, 0.08),
    "green": (0.08, 0.55, 0.15),
}
HELD_OUT_COLOUR = "green"
TRAIN_COLOURS = tuple(c for c in COLOURS if c != HELD_OUT_COLOUR)


@dataclass(frozen=True)
class EpisodeSpec:
    task: int
    seed: int
    colour: str = BLACK

    def __post_init__(self):
        if not 0 <= self.task < NUM_TASKS:
            raise ValueError(f"task {self.task}: {SUITE} has tasks 0-{NUM_TASKS - 1}")
        if not (0 <= self.seed < EVAL_STARTS or self.seed >= TRAIN_SEED_BASE):
            raise ValueError(f"seed {self.seed}: use 0-{EVAL_STARTS - 1} (evaluation) or >= {TRAIN_SEED_BASE} (training)")
        if self.colour != BLACK and self.colour not in COLOURS:
            raise ValueError(f"unknown bowl colour {self.colour!r}")

    @property
    def id(self) -> str:
        return f"t{self.task}/s{self.seed}/{self.colour}"

    @property
    def task_name(self) -> str:
        """The harness's name for the task."""
        return f"{SUITE}_t{self.task}"

    @property
    def training(self) -> bool:
        return is_training_seed(self.seed)

    def to_dict(self) -> dict:
        return asdict(self)


def is_training_seed(seed: int) -> bool:
    return seed >= TRAIN_SEED_BASE


def instruction_for(instruction: str, colour: str) -> str:
    """The benchmark's instruction, naming the bowl's colour."""
    if colour == BLACK:
        return instruction
    if "black bowl" not in instruction:
        raise ValueError(f"no 'black bowl' to recolour in {instruction!r}")
    return instruction.replace("black bowl", f"{colour} bowl")


def training_specs(per_task: int, *, recoloured: float, offset: int = 0, tasks: list[int] | None = None,
                   seed: int = 0) -> list[EpisodeSpec]:
    """`per_task` fresh layouts per task, interleaved over tasks so that a run cut short stays balanced.

    `recoloured` is the share with a coloured bowl. Stages use different `offset`s so that the
    student's practice runs never repeat a layout the teacher was recorded on.
    """
    rng = random.Random(f"colours-{seed}-{offset}")
    tasks = list(range(NUM_TASKS)) if tasks is None else tasks
    return [EpisodeSpec(t, TRAIN_SEED_BASE + offset + i,
                        rng.choice(TRAIN_COLOURS) if rng.random() < recoloured else BLACK)
            for i in range(per_task) for t in tasks]


def eval_specs(per_task: int, *, colour: str = BLACK, tasks: list[int] | None = None) -> list[EpisodeSpec]:
    """The first `per_task` stored starts of every task: the same episodes for every model."""
    if per_task > EVAL_STARTS:
        raise ValueError(f"LIBERO stores {EVAL_STARTS} starts per task, not {per_task}")
    tasks = list(range(NUM_TASKS)) if tasks is None else tasks
    return [EpisodeSpec(t, i, colour) for i in range(per_task) for t in tasks]
