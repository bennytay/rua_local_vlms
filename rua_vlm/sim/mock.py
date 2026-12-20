"""A toy pick-and-place session with Neso's tool API, for tests and dry runs without LIBERO.

A bowl (red) must go onto a plate (green). Images are 64x64 drawings from above (`main`) and
around the gripper (`wrist`). Tool results use the same JSON layout as Neso's LIBERO tools, so
the agent loop, episode files, SFT samples and scoring can all be exercised end to end on a CPU.
"""

from __future__ import annotations

import json
import random
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from ..chat import encode_png
from .session import SessionStatus, ToolResult

TABLE_Z = 0.0
BOWL_HALF = np.array([0.04, 0.04, 0.025])
GRASP_RADIUS = 0.045  # anywhere over the bowl's footprint
PLACE_RADIUS = 0.04


class MockSession:
    def __init__(self, seed: int = 0, max_actions: int = 200, image_size: int = 64):
        rng = random.Random(seed)
        self.bowl = np.array([rng.uniform(0.35, 0.6), rng.uniform(-0.25, 0.25), TABLE_Z + BOWL_HALF[2]])
        self.plate = np.array([rng.uniform(0.35, 0.6), rng.uniform(-0.25, 0.25), TABLE_Z + 0.005])
        while np.linalg.norm(self.plate[:2] - self.bowl[:2]) < 0.15:
            self.plate[1] = rng.uniform(-0.25, 0.25)
        self.tcp = np.array([0.3, 0.0, 0.3])
        self.gripper_open = True
        self.held = False
        self.size = image_size
        self._initialized = False
        self._status = SessionStatus(max_actions=max_actions)
        self.instruction = "pick up the black bowl and place it on the plate"
        self.meta = {"environment": "mock", "seed": seed, "max_actions": max_actions}

    # -- world ----------------------------------------------------------------------------------
    def _success(self) -> bool:
        on_plate = np.linalg.norm(self.bowl[:2] - self.plate[:2]) < PLACE_RADIUS
        return bool(on_plate and not self.held and self.bowl[2] < TABLE_Z + 0.05)

    def _state(self) -> dict:
        return {"eef_position": [round(float(v), 5) for v in self.tcp], "eef_rotation_deg": [180.0, 0.0, 0.0],
                "gripper": 1.0 if self.gripper_open else 0.0}

    def _draw(self, centre: np.ndarray, scale: float) -> bytes:
        img = Image.new("RGB", (self.size, self.size), (200, 190, 170))
        d = ImageDraw.Draw(img)

        def px(p):
            return ((p[1] - centre[1]) * -scale + self.size / 2, (p[0] - centre[0]) * -scale + self.size / 2)

        for obj, colour, r in ((self.plate, (60, 170, 60), 0.05), (self.bowl, (180, 40, 40), 0.04)):
            x, y = px(obj)
            d.ellipse([x - r * scale, y - r * scale, x + r * scale, y + r * scale], fill=colour)
        x, y = px(self.tcp)
        d.line([x - 4, y, x + 4, y], fill=(30, 30, 200), width=2)
        d.line([x, y - 4, x, y + 4], fill=(30, 30, 200), width=2)
        return encode_png(img)

    def _observation(self) -> tuple[dict, list[bytes]]:
        images = [self._draw(np.array([0.45, 0.0, 0.0]), 100.0), self._draw(self.tcp, 300.0)]
        meta = {name: {"mimeType": "image/png", "width": self.size, "height": self.size} for name in ("main", "wrist")}
        return {"state": self._state(), "images": meta}, images

    def _result(self, payload: dict) -> ToolResult:
        obs, images = self._observation()
        payload = {**payload, "observation": obs}
        return ToolResult(json.dumps(payload), images, task_success=bool(payload.get("task_success", False)))

    # -- tools ----------------------------------------------------------------------------------
    def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        if name != "init" and not self._initialized:
            return ToolResult("Environment is not initialized. Call init({}) first.", is_error=True)
        if name == "init":
            if self._initialized:
                return ToolResult("Environment is already initialized.", is_error=True)
            self._initialized = True
            info = {"robot_type": "mock_panda", "images": {"main": "top view", "wrist": "gripper view"},
                    "position_unit": "m", "rotation_unit": "deg"}
            obs, images = self._observation()
            return ToolResult(json.dumps({"environment_info": info, "observation": obs}), images)
        if name == "get_observation":
            obs, images = self._observation()
            return ToolResult(json.dumps(obs), images)
        if name not in ("move_to", "move_by", "set_gripper"):
            return ToolResult(f"Unknown tool: {name}", is_error=True)
        if self._status.success:
            return ToolResult("RuntimeError: Task objective is already complete", is_error=True)
        try:
            self._act(name, args)
        except (KeyError, TypeError, ValueError) as exc:
            return ToolResult(f"{type(exc).__name__}: {exc}", is_error=True)
        self._status.num_actions += 1
        self._status.success = self._success()
        self._status.ever_succeeded |= self._status.success
        return self._result({"task_success": self._status.success})

    def _act(self, name: str, args: dict) -> None:
        if name == "set_gripper":
            want_open = {"open": True, "close": False}[args["gripper"]]
            if not want_open and self.gripper_open:
                near = np.linalg.norm(self.tcp[:2] - self.bowl[:2]) < GRASP_RADIUS
                self.held = bool(near and abs(self.tcp[2] - self.bowl[2]) < BOWL_HALF[2] + 0.01)
            if want_open and self.held:
                self.held = False
                self.bowl[2] = TABLE_Z + BOWL_HALF[2]
            self.gripper_open = want_open
            return
        key = "eef_position" if name == "move_to" else "eef_position_delta"
        if key not in args:
            raise KeyError(key)
        vec = np.asarray(args[key], dtype=float)
        if vec.shape != (3,):
            raise ValueError(f"{key} must have three values")
        target = vec if name == "move_to" else self.tcp + vec
        target[2] = max(target[2], TABLE_Z + 0.005)
        delta = target - self.tcp
        self.tcp = target
        if self.held:
            self.bowl = self.bowl + delta

    @property
    def status(self) -> SessionStatus:
        return self._status

    def privileged_state(self) -> dict[str, Any]:
        def box(p, half):
            return {"position": p.tolist(), "lo": (p - half).tolist(), "hi": (p + half).tolist()}

        return {"target": "bowl", "goal": "plate",
                "objects": {"bowl": box(self.bowl, BOWL_HALF), "plate": box(self.plate, np.array([0.05, 0.05, 0.005]))},
                "tcp": self.tcp.tolist(), "held": "bowl" if self.held else None, "gripper_open": self.gripper_open}

    def close(self) -> None:
        pass
