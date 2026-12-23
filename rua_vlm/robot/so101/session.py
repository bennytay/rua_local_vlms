"""The model plays the real arm: Fast-RUA's harness with `So101Server` where its simulator was.

Prompt, tools and pictures are those of training (gripper_only.py stands in for the fixed camera and the
depth). Nothing on a real table reports success, so the arm looks: after something was carried and let
go, a bowl standing where the plate is ends the attempt as solved.
"""

from __future__ import annotations

import logging
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .. import harness  # noqa: F401  (puts rua_harness on the path)

from rua_harness.benches import armhost  # isort: skip
from rua_harness.benches.libero.session import LiberoSession  # isort: skip
from rua_harness.kernel import host as kernel  # isort: skip
from rua_harness.runtime import card  # isort: skip
from rua_harness.vision.cameras import Camera  # isort: skip
from rua_harness.vision.rgbd import DepthView  # isort: skip

from ...config import PlayConfig, So101Config  # isort: skip
from ..gripper_only import LIBERO_TABLE_Z, GripperOnlyHost, Placed, Shape, map_depth  # isort: skip
from . import arm as arm_module  # isort: skip
from .server import So101Server  # isort: skip

log = logging.getLogger(__name__)

ON_PLATE_M = 0.03  # between the middles of bowl and plate
NEAR_M, FAR_M = 0.17, 0.31  # where the arm works well


def shapes(cfg: So101Config) -> tuple[Shape, Shape]:
    return (Shape("bowl", cfg.bowl_rim, cfg.bowl_base, cfg.bowl_height),
            Shape("plate", cfg.plate_rim, cfg.plate_base, cfg.plate_height))


class So101Host(GripperOnlyHost):
    table_z = LIBERO_TABLE_Z  # where the server puts the table for the model

    def __init__(self, session, opened, **kwargs):
        self.shapes = session.shapes
        self.plate: Placed | None = None  # where it was last seen: the bowl will hide it
        self.carried = False
        super().__init__(session, opened, **kwargs)

    def _slipped(self, moved: bool = True) -> list[str]:
        self.carried |= bool(self.holding and moved)
        return super()._slipped(moved)

    def _look_again(self) -> None:
        obs = self._call("look")["obs"]
        c = obs["cameras"]["agentview"]
        camera = Camera("agentview", float(c["focal"]), np.asarray(c["pose"], float), int(c["width"]), int(c["height"]),
                        k=c["k"])
        image = obs["images"]["agentview"]
        view = DepthView("agentview", image, np.zeros(image.shape[:2], np.float32), camera, obs["robot"]["agentview"],
                         step=int(obs["step"]))
        self.objects = self._place(view)
        view.depth = map_depth(camera, self.table_z, self.objects)
        self.kept, self.moved = view, False
        self.looks += 1
        self._views = None
        done = self._bowl_on_plate()
        plates = [o for o in self.objects if o.shape.words == "plate"]
        if len(plates) == 1:
            self.plate = plates[0]
        self.log({"kind": "look_again", "done": done, "objects": [(o.shape.words, round(o.x, 4), round(o.y, 4)) for o in self.objects]})
        for item in self.objects:
            log.info("%s", self.session.place_words(item))
        if done:
            self.session.call("done")

    def _bowl_on_plate(self) -> bool:
        if not self.carried or self.plate is None:
            return False
        return any(math.hypot(o.x - self.plate.x, o.y - self.plate.y) < ON_PLATE_M
                   for o in self.objects if o.shape.words == "bowl")


class So101Session(LiberoSession):
    host_class = So101Host

    def __init__(self, server: So101Server, cfg: So101Config, instruction: str):
        super().__init__({"task_name": "libero_spatial_t0", "eval_seed": 0}, python=sys.executable, profile="libero")
        self._server, self.instructed, self.budget = server, instruction, cfg.step_limit
        self.shapes = shapes(cfg)

    def start_server(self, log_path: Path) -> None:
        self.server = self._server

    def open_args(self) -> dict[str, Any]:
        return {"instruction": self.instructed, "horizon": self.budget}

    def place_words(self, item: Placed) -> str:
        """Where something stands, for whoever set the table."""
        x, y = np.array([item.x, item.y]) - self._server.shift[:2]
        away = math.hypot(x, y)
        far = "" if NEAR_M < away < FAR_M else f": keep it {100 * NEAR_M:.0f} to {100 * FAR_M:.0f} cm from the base"
        return (f"{item.shape.words}: {100 * x:.0f} cm in front of the base's middle, {100 * abs(y):.0f} cm to its "
                f"{'left' if y > 0 else 'right'}{far}")

    def conclude(self, timeout_s: float) -> dict | None:
        # the model may stop without having looked at what it did last
        if self.host is not None and self.host.moved and not self.host.holding and not self.over:
            try:
                self.host._look_again()
            except Exception as exc:  # noqa: BLE001 - then nobody saw it succeed
                log.warning("no last look: %s", exc)
        return super().conclude(timeout_s)


def prepare_harness() -> None:
    """What the harness assumes of its simulators and of Linux, and isn't so here."""
    armhost.HOLD_MIN_M = arm_module.HOLDS
    if sys.platform == "darwin" and "setrlimit" not in kernel.BOOT:
        # macOS refuses some of the limits the harness puts on the process that runs the model's scripts
        kernel.BOOT = ("import resource as _r\n_set = _r.setrlimit\ndef _try(*a):\n    try: _set(*a)\n"
                       "    except (ValueError, OSError): pass\n_r.setrlimit = _try\n" + kernel.BOOT)


def play(server: So101Server, gateway, play_cfg: PlayConfig, cfg: So101Config, instruction: str, folder: Path):
    """One attempt; the harness's records (pictures, scripts, transcript) are kept in `folder`."""
    from ..play import InfrastructureError, check_sam3, play_session, to_episode

    prepare_harness()
    check_sam3(play_cfg.sam3_url)
    folder.mkdir(parents=True, exist_ok=True)
    session = So101Session(server, cfg, instruction)
    # before the arm moves: on the Mac this takes 15 s, or as much of the first step
    gateway.preread(card.system_prompt(session.prompt_folder(), variant=session.prompt_variant()), session.tools())
    run = play_session(session, gateway, play_cfg, folder)
    episode = to_episode(folder.name, run.rec.dir, gateway)
    if not session.perception:
        raise InfrastructureError(f"SAM 3 was not usable: {session.errors}")
    return episode
