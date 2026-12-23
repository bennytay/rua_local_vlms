"""Prints how far (m) each task's training layouts put any object outside the range of LIBERO's stored ones."""

import sys

import numpy as np

from rua_vlm.robot.sim_server import StudySim
from rua_vlm.tasks import TRAIN_SEED_BASE


def positions(sim) -> np.ndarray:
    return sim._object_positions() - sim.body_world("robot0_base")[:3, 3]


for task in map(int, sys.argv[1:]):
    sim = StudySim(f"libero_spatial_t{task}")
    stored, fresh = [], []
    for seeds, seen in ((range(0, 50, 8), stored), (range(TRAIN_SEED_BASE, TRAIN_SEED_BASE + 3), fresh)):
        for seed in seeds:
            sim.reset(seed)
            seen.append(positions(sim))
    outside = np.maximum(np.min(stored, 0) - fresh, fresh - np.max(stored, 0)).max()
    print("outside", task, round(float(outside), 3), flush=True)
