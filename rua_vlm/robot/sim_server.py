"""The simulator process: Fast-RUA's LIBERO server, plus fresh training layouts and recoloured bowls.

Run by `StudySession` as `python -m rua_vlm.robot.sim_server <fd>` in the LIBERO environment, with the
harness and this repo on PYTHONPATH. Only numpy, the standard library and the harness are imported.
"""

from __future__ import annotations

import sys

import numpy as np
from rua_harness.benches.armserver import main as serve
from rua_harness.benches.libero import server, sim
from rua_harness.benches.libero.protocol import official_steps

from rua_vlm.tasks import BLACK, COLOURS, instruction_for, is_training_seed

BOWL_MATERIAL = "akita_black_bowl"
MAX_SETTLING_M = 0.02  # a bowl dropping into place moves up to 1.5 cm; overlapping objects fly 3 to 30 cm
LAYOUT_TRIES = 30
REDRAW_STEP = 10_000_000  # far past every training seed, so a redraw never equals another episode's start


class StudySim(sim.LiberoSim):
    """`reset` also takes training seeds, and paints the bowls."""

    colour = BLACK

    def reset(self, seed: int) -> dict:
        facts = self._fresh_layout(int(seed)) if is_training_seed(int(seed)) else super().reset(seed)
        facts["bowl_colour"] = self.colour
        facts["instruction"] = instruction_for(facts["instruction"], self.colour)
        if self.colour != BLACK:
            self._paint(COLOURS[self.colour])
        return facts

    def _fresh_layout(self, seed: int) -> dict:
        """A start sampled from the task's own regions, which is how LIBERO made its 50 stored ones.

        The parent always loads a stored start (seed % 50), and those are the evaluation episodes. LIBERO
        also samples layouts in which objects overlap; the simulator then throws them apart, and the bowl
        may no longer be where the instruction says. Those are drawn again.

        LIBERO places a bowl on the stove or cabinet by adding the fixture's new position to its current
        one, so it needs a model whose fixtures are still at the origin: `hard_reset` rebuilds it. The
        harness turns that off, which is harmless for stored starts, as they overwrite every position.
        """
        self.env.set_init_state = self._keep_sampled_layout
        self.rs.hard_reset = True
        try:
            for attempt in range(LAYOUT_TRIES):
                facts = super().reset(seed + attempt * REDRAW_STEP)
                if self._moved_m() < MAX_SETTLING_M:
                    return {**facts, "seed": seed, "init_state": None}
        finally:
            self.rs.hard_reset = False
            del self.env.set_init_state
        raise RuntimeError(f"no layout without overlapping objects in {LAYOUT_TRIES} tries (seed {seed})")

    def _keep_sampled_layout(self, _state) -> None:
        self.rs.sim.forward()
        self.sampled = self._object_positions()

    def _object_positions(self) -> np.ndarray:
        rs = self.rs
        return np.array([rs.sim.data.body_xpos[rs.obj_body_id[name]] for name in rs.objects_dict])

    def _moved_m(self) -> float:
        """How far the settling moved any object sideways."""
        return float(np.linalg.norm((self._object_positions() - self.sampled)[:, :2], axis=1).max())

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
    def open(self, task: str, seed: int, colour: str = BLACK, spare_steps: int = 0, **options) -> dict:
        """`spare_steps`: simulated beyond the task's budget; the session keeps count of what they're used for."""
        StudySim.colour = colour
        sim.P.official_steps = lambda name: official_steps(name) + spare_steps
        opened = super().open(task, seed, **options)
        opened["facts"]["horizon"] = official_steps(task)  # what the task card says
        return opened


if __name__ == "__main__":
    server.S.LiberoSim = StudySim  # what Server.open builds
    serve(sys.argv[1:], StudyServer())
