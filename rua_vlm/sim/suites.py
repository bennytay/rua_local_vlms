"""Benchmarks and the episodes they are made of.

| benchmark           | simulator install        | LIBERO suite(s)        | episodes                         |
|---------------------|--------------------------|------------------------|----------------------------------|
| libero_spatial      | LIBERO-PRO (superset)    | libero_spatial         | 10 tasks x init states 0..49     |
| libero_pro_spatial  | LIBERO-PRO               | libero_spatial_swap    | 10 tasks x init states 0..49     |
| libero_plus_spatial | LIBERO-plus (own venv)   | libero_spatial         | 500 of 2,402 variants, stratified |

LIBERO-PRO's `_swap` suite is the "Position" perturbation (objects trade places), the headline
test of part 2. Other PRO perturbations can be added to `PRO_SPATIAL_SUITES` once their files are
installed (infra/setup_sim.sh prints what it found). LIBERO-plus replaces the `libero` package,
so it lives in its own interpreter; `interpreter_env` names the variable that points at it.
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass

PRO_SPATIAL_SUITES = ("libero_spatial_swap",)
PLUS_SPATIAL_VARIANTS = 2402
PLUS_SAMPLE = 500


@dataclass(frozen=True)
class EpisodeSpec:
    benchmark: str
    suite: str
    task: int  # index within the suite
    init_state: int
    seed: int = 0  # sampling seed; LIBERO's initial states are fixed per index

    @property
    def id(self) -> str:
        return f"{self.benchmark}/{self.suite}/t{self.task:04d}/i{self.init_state:03d}/s{self.seed}"

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Benchmark:
    name: str
    interpreter_env: str  # env var with the simulator venv's python
    suites: tuple[str, ...]
    tasks: int | None  # tasks per suite; None = ask the installed suite
    init_states: int  # initial states per task used for evaluation

    def episodes(self, *, per_task: int | None = None, seed: int = 0, sample: int | None = None,
                 sample_seed: int = 0) -> list[EpisodeSpec]:
        per_task = self.init_states if per_task is None else per_task
        specs = []
        for suite in self.suites:
            n_tasks = self.tasks if self.tasks is not None else _installed_task_count(suite)
            for task in range(n_tasks):
                for init_state in range(per_task):
                    specs.append(EpisodeSpec(self.name, suite, task, init_state, seed))
        if sample is not None and sample < len(specs):
            specs = stratified_sample(specs, sample, sample_seed)
        return specs


BENCHMARKS: dict[str, Benchmark] = {
    "libero_spatial": Benchmark("libero_spatial", "RUA_PY_LIBERO", ("libero_spatial",), 10, 50),
    "libero_pro_spatial": Benchmark("libero_pro_spatial", "RUA_PY_LIBERO", PRO_SPATIAL_SUITES, 10, 50),
    # One episode per registered variant, as in the LIBERO-plus protocol; we evaluate a fixed
    # stratified sample of PLUS_SAMPLE variants (same sample for every model).
    "libero_plus_spatial": Benchmark("libero_plus_spatial", "RUA_PY_LIBERO_PLUS", ("libero_spatial",), None, 1),
    # Toy world (rua_vlm.sim.mock) for tests and dry runs; runs in any interpreter.
    "mock": Benchmark("mock", "", ("mock",), 2, 10),
}


def get_benchmark(name: str) -> Benchmark:
    try:
        return BENCHMARKS[name]
    except KeyError:
        raise KeyError(f"Unknown benchmark {name!r}; choose from {sorted(BENCHMARKS)}") from None


def eval_episodes(name: str, *, per_task: int = 50, seed: int = 0) -> list[EpisodeSpec]:
    bench = get_benchmark(name)
    if name == "libero_plus_spatial":
        return bench.episodes(per_task=1, seed=seed, sample=PLUS_SAMPLE, sample_seed=0)
    return bench.episodes(per_task=min(per_task, bench.init_states), seed=seed)


def stratified_sample(specs: list[EpisodeSpec], n: int, seed: int) -> list[EpisodeSpec]:
    """Fixed-size sample spread evenly over (suite, category) groups; deterministic.

    LIBERO-plus orders variants by perturbation category, so equal-width strata over the task
    index keep every category represented without depending on its metadata file.
    """
    rng = random.Random(seed)
    ordered = sorted(specs, key=lambda s: (s.suite, s.task, s.init_state))
    bounds = [round(i * len(ordered) / n) for i in range(n + 1)]
    return [ordered[rng.randrange(bounds[i], bounds[i + 1])] for i in range(n)]


def _installed_task_count(suite: str) -> int:
    """Task count of an installed suite (needs the simulator's `libero` package)."""
    cache = os.environ.get("RUA_SUITE_SIZES")
    if cache:
        sizes = json.loads(cache)
        if suite in sizes:
            return int(sizes[suite])
    from libero.libero import benchmark as libero_benchmark

    return libero_benchmark.get_benchmark_dict()[suite]().get_num_tasks()
