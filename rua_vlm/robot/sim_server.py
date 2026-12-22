"""The simulator process: Fast-RUA's LIBERO server, plus fresh training layouts and recoloured bowls.

Run by `StudySession` as `python -m rua_vlm.robot.sim_server <fd>` in the LIBERO environment, with the
harness and this repo on PYTHONPATH. Only numpy, the standard library and the harness are imported.
"""

from __future__ import annotations

import sys

import numpy as np
from rua_harness.benches.armserver import main as serve
from rua_harness.benches.libero import server, sim

from rua_vlm.tasks import BLACK, COLOURS, instruction_for, is_training_seed

BOWL_MATERIAL = "akita_black_bowl"


class StudySim(sim.LiberoSim):
    """`reset` also takes training seeds, and paints the bowls."""

    colour = BLACK

    def reset(self, seed: int) -> dict:
        # The parent always loads one of LIBERO's 50 stored starts (seed % 50). Those are the evaluation
        # episodes, so training seeds keep the placement the simulator just sampled from the task's own
        # regions, which is how LIBERO generated its stored starts.
        fresh = is_training_seed(int(seed))
        if fresh:
            self.env.set_init_state = self._keep_sampled_layout
        try:
            facts = super().reset(seed)
        finally:
            if fresh:
                del self.env.set_init_state
        if fresh:
            facts["init_state"] = None
        facts["bowl_colour"] = self.colour
        facts["instruction"] = instruction_for(facts["instruction"], self.colour)
        if self.colour != BLACK:
            self._paint(COLOURS[self.colour])
        return facts

    def _keep_sampled_layout(self, _state) -> None:
        self.rs.sim.forward()

    def _paint(self, rgb: tuple[float, float, float]) -> None:
        import mujoco

        names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_MATERIAL, i) or "" for i in range(self.model.nmat)]
        bowls = [i for i, name in enumerate(names) if BOWL_MATERIAL in name]
        if not bowls:
            raise RuntimeError(f"no {BOWL_MATERIAL} material to recolour among {names}")
        for i in bowls:
            self.model.mat_texid[i] = -1  # a plain colour instead of the dark texture
            self.model.mat_rgba[i] = np.array([*rgb, 1.0])


class StudyServer(server.Server):
    def open(self, task: str, seed: int, colour: str = BLACK, **options) -> dict:
        StudySim.colour = colour
        return super().open(task, seed, **options)


if __name__ == "__main__":
    server.S.LiberoSim = StudySim  # what Server.open builds
    serve(sys.argv[1:], StudyServer())
