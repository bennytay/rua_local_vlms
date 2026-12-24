"""An SO-101 on a table in MuJoCo, behind the same two objects as the real one: servos and a camera.

For trying the control software without the arm: `rua so101 play --sim`, and the tests. The arm is the
official model (`infra/setup_so101_sim.sh`), its servos as soft as the real ones at LeRobot's settings, so it
sags; the camera is mounted a little off and its lens bends as the real one does. Time is simulated: `sleep`
steps the physics.
"""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

if sys.platform == "linux":
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import cv2
import mujoco
import numpy as np

from . import calibrate, model
from .camera import CV_TO_GL, Eye
from .servos import TICK, Reading

REPO = Path(__file__).resolve().parents[3]
ARM_XML = REPO / "third_party" / "SO-ARM100" / "Simulation" / "SO101" / "so101_new_calib_camera.xml"
STIFF = 17.8  # Nm/rad, what the official model gives for LeRobot's gains
JAW_FORCE = 1.2  # Nm, about half of what the servo can do, as `Servos.power` limits it
PLAIN = (3000, 1720)  # the plain picture the bent one is made from
PLAIN_FOCAL = 760.0


@dataclass(frozen=True)
class Item:
    """A round open dish made of flat pieces, like gripper_only.Shape."""

    name: str
    rim: float
    base: float
    height: float
    rgb: tuple[float, float, float]
    mass: float = 0.08
    handle: float | None = None  # where a loop sticks out of the rim (rad, 0 is away from the arm), 3 cm long


BOWL = Item("bowl", 0.056, 0.026, 0.053, (0.05, 0.05, 0.05))
RED_BOWL = replace(BOWL, rgb=(0.8, 0.05, 0.05))  # fake_sam3 can't tell a black one from the servos
PLATE = Item("plate", 0.069, 0.045, 0.017, (0.92, 0.92, 0.92), 0.25)


class World:
    def __init__(self, items: dict[str, tuple[Item, float, float]] | None = None, *, table_z: float = 0.0,
                 board: tuple[float, float, float] | None = None, mount_off_deg: float = 0.0, mount_off_m: float = 0.0,
                 zero_off_deg: float = 0.0, slack_deg: float = 0.0, seed: int = 0,
                 eye: Eye | None = None):
        """`items`: name -> (what, x, y). `board`: x, y and yaw of the calibration sheet. The rest is how far
        the arm is from its nominal self: the camera's mounting, the joints' zeros, the play in the gears."""
        if not ARM_XML.exists():
            raise FileNotFoundError(f"no arm model at {ARM_XML}: run infra/setup_so101_sim.sh")
        self.random = np.random.default_rng(seed)
        spec = mujoco.MjSpec.from_file(str(ARM_XML))
        spec.option.timestep = 0.002
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10
        spec.visual.global_.offwidth, spec.visual.global_.offheight = PLAIN
        spec.visual.map.znear = 0.005
        spec.visual.headlight.ambient[:] = 0.45
        spec.visual.headlight.diffuse[:] = 0.35
        spec.visual.headlight.specular[:] = 0
        world = spec.worldbody
        world.add_light(pos=[0.2, 0.3, 1.5], dir=[0, -0.2, -1], diffuse=[0.35] * 3, specular=[0, 0, 0])
        world.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], pos=[0, 0, table_z],
                       rgba=[0.62, 0.50, 0.36, 1], friction=[0.7, 0.005, 0.0001])
        self._hand_shapes(spec)
        for name, (item, x, y) in (items or {}).items():
            self._dish(spec, name, item, x, y, table_z)
        if board:
            self._sheet(spec, board, table_z)
        self.eye = eye or Eye.nominal()
        self.eye = self._mounted(mount_off_deg, mount_off_m)
        if self.eye.in_hand[1, 3] < 0:  # its mount is on the other side of the hand too
            mount, half = spec.body("wrist_camera_mount"), np.zeros(4)
            mujoco.mju_mulQuat(half, np.array([0.0, 0, 0, 1]), mount.quat)
            mount.pos, mount.quat = mount.pos * [-1, -1, 1], half
        pose = self.eye.in_hand @ CV_TO_GL
        spec.body("gripper").add_camera(name="wrist", pos=pose[:3, 3], quat=_quat(pose[:3, :3]),
                                        fovy=math.degrees(2 * math.atan(PLAIN[1] / 2 / PLAIN_FOCAL)))
        self.model = spec.compile()
        self.model.actuator_gainprm[:, 0] = STIFF
        self.model.actuator_biasprm[:, 1:3] = (-STIFF, 0.0)
        self.model.actuator_forcerange[5] = (-JAW_FORCE, JAW_FORCE)
        self.data = mujoco.MjData(self.model)
        self.zero = np.append(np.radians(self.random.normal(0, zero_off_deg, 5)) if zero_off_deg else np.zeros(5), 0.0)
        self.zero[[0, 4]] = 0.0  # these two can't be found and needn't be: see calibrate
        self.slack = slack_deg
        self.play = np.zeros(6)
        self._renderer = None
        self.place(np.append(np.radians([0, -95, 85, 70, 0]), 0.2))

    def _mounted(self, off_deg: float, off_m: float) -> Eye:
        eye = self.eye
        in_hand = eye.in_hand.copy()
        if off_deg or off_m:
            axis = self.random.normal(size=3)
            away = self.random.normal(size=3)
            in_hand[:3, :3] = _turn(axis / np.linalg.norm(axis), math.radians(off_deg)) @ in_hand[:3, :3]
            in_hand[:3, 3] += off_m * away / np.linalg.norm(away)
        return Eye(eye.lens, in_hand)

    def _hand_shapes(self, spec) -> None:
        """Solid fingers: MuJoCo fills in a mesh's hollows, and the palm's would fill the gap between the jaws."""
        for body, parts in (("gripper", {"palm": model._PALM, "finger": model._FINGER}), ("moving_jaw_so101_v1", {"jaw": model._JAW})):
            for geom in spec.body(body).geoms:
                if geom.classname.name == "collision":
                    geom.contype = geom.conaffinity = 0
            for name, corners in parts.items():
                spec.add_mesh(name=f"solid_{name}", uservert=(np.array(corners) / 1000).ravel())
                spec.body(body).add_geom(name=f"solid_{name}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"solid_{name}",
                                         group=3, mass=0, friction=[1.0, 0.01, 0.0005], condim=4, contype=1, conaffinity=1)
        # the two flat pads near the fingertips, which do the gripping
        for body, at, size in (("gripper", (-11.0, -0.3, -98.0), (3.1, 5.0, 5.5)), ("moving_jaw_so101_v1", (-9.2, -77.0, 18.8), (3.1, 6.0, 4.8))):
            spec.body(body).add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, pos=np.array(at) / 1000, size=np.array(size) / 1000,
                                     group=3, mass=0, friction=[1.0, 0.01, 0.0005], condim=4, contype=1, conaffinity=1)

    @staticmethod
    def _dish(spec, name: str, item: Item, x: float, y: float, table_z: float, pieces: int = 24) -> None:
        body = spec.worldbody.add_body(name=name, pos=[x, y, table_z + 0.001])
        body.add_freejoint()
        look = dict(rgba=[*item.rgb, 1], friction=[0.8, 0.01, 0.0005], condim=4)
        thick = 0.0015
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[item.base, 0.002, 0], pos=[0, 0, 0.002],
                      mass=item.mass / 2, **look)
        # the wall curves up: (share of the way out from foot to rim, share of the height)
        curve = [(item.base + out * (item.rim - item.base), up * item.height) for out, up in ((0, 0), (0.65, 0.3), (0.92, 0.65), (1, 1))]
        for (r0, z0), (r1, z1) in zip(curve, curve[1:]):
            slope, length = math.atan2(r1 - r0, z1 - z0), math.hypot(r1 - r0, z1 - z0)
            middle = (r0 + r1) / 2 - thick
            for k in range(pieces):
                a = 2 * math.pi * k / pieces
                turn = _turn(np.array([0, 0, 1.0]), a) @ _turn(np.array([0, 1.0, 0]), slope)
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, mass=item.mass / 6 / pieces, quat=_quat(turn),
                              pos=[middle * math.cos(a), middle * math.sin(a), (z0 + z1) / 2],
                              size=[thick, r1 * math.tan(math.pi / pieces), length / 2], **look)

        if item.handle is not None:
            turn = _turn(np.array([0, 0, 1.0]), item.handle)
            for out, side, size in ((0.013, 0.013, [0.015, 0.003, 0.003]), (0.013, -0.013, [0.015, 0.003, 0.003]), (0.027, 0, [0.003, 0.016, 0.003])):
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, mass=0.003, quat=_quat(turn), size=size,
                              pos=turn @ [item.rim + out, side, item.height - 0.004], **look)

    @staticmethod
    def _sheet(spec, board, table_z: float) -> None:
        scale = 60
        size = [n * scale for n in calibrate.SQUARES]
        image = cv2.cvtColor(calibrate.board(calibrate.SQUARE_MM / 1000).generateImage(tuple(size)), cv2.COLOR_GRAY2RGB)
        texture = spec.add_texture(name="sheet", type=mujoco.mjtTexture.mjTEXTURE_2D, width=size[0], height=size[1], nchannel=3)
        texture.data = image.tobytes()
        material = spec.add_material(name="sheet")
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "sheet"
        spec.worldbody.add_geom(name="paper", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0.1485, 0.105, 0.1], rgba=[0.95, 0.95, 0.95, 1],
                                pos=[board[0], board[1], table_z + 0.0001], quat=_quat(_turn(np.array([0, 0, 1.0]), board[2])),
                                contype=0, conaffinity=0)
        half = [n * calibrate.SQUARE_MM / 2000 for n in calibrate.SQUARES]
        spec.worldbody.add_geom(name="sheet", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[*half, 0.1], material="sheet",
                                pos=[board[0], board[1], table_z + 0.0003], quat=_quat(_turn(np.array([0, 0, 1.0]), board[2])),
                                contype=0, conaffinity=0)

    # --- state -------------------------------------------------------------------------------------

    def place(self, joints: np.ndarray) -> None:
        """Put the switched-off arm somewhere, as a hand would."""
        self.data.qpos[:6] = joints
        self.data.qvel[:6] = 0
        self.data.ctrl[:] = joints
        self.play = np.append(np.radians(self.random.normal(0, self.slack, 5)), 0.0) if self.slack else np.zeros(6)
        mujoco.mj_forward(self.model, self.data)

    def where(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    def step(self, seconds: float) -> None:
        mujoco.mj_step(self.model, self.data, max(1, round(seconds / self.model.opt.timestep)))

    def render(self) -> np.ndarray:
        """The raw picture of the bent lens."""
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, PLAIN[1], PLAIN[0])
            self._options = mujoco.MjvOption()
            self._options.geomgroup[3] = 0
            for g in range(self.model.ngeom):  # the camera is not in its own picture
                if self.model.geom(g).bodyid[0] in (self.model.body("wrist_camera").id, self.model.body("wrist_camera_mount").id):
                    self.model.geom_group[g] = 3
            w, h = self.eye.lens.size
            ys, xs = np.mgrid[:h, :w]
            rays = self.eye.lens.rays(np.column_stack([xs.ravel(), ys.ravel()]))
            at = rays[:, :2] / rays[:, 2:] * PLAIN_FOCAL + [(PLAIN[0] - 1) / 2, (PLAIN[1] - 1) / 2]
            self._at = at.reshape(h, w, 2).astype(np.float32)
        self._renderer.update_scene(self.data, "wrist", self._options)
        self._renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        return cv2.remap(self._renderer.render(), self._at[..., 0], self._at[..., 1], cv2.INTER_LINEAR)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class SimServos:
    """`servos.Servos` for a `World`."""

    def __init__(self, world: World):
        self.world = world
        self.powered = False

    def read(self) -> Reading:
        # what is read is off by the zeros and the play in the gears, and comes in whole ticks
        joints = self.world.data.qpos[:6] - self.world.zero - self.world.play
        return Reading(np.round(joints / TICK) * TICK)

    def write(self, joints: np.ndarray) -> None:
        if self.powered:
            self.world.data.ctrl[:6] = np.asarray(joints) + self.world.zero

    def power(self, on: bool) -> None:
        self.powered = on
        if on:
            self.write(self.read().joints)

    def sleep(self, seconds: float) -> None:
        self.world.step(seconds)

    def now(self) -> float:
        return float(self.world.data.time)

    def close(self) -> None:
        pass


class SimCamera:
    def __init__(self, world: World):
        self.world = world

    def read(self) -> np.ndarray:
        return self.world.render()

    def close(self) -> None:
        self.world.close()


def _turn(axis: np.ndarray, angle: float) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(axis, float) * angle)[0]


def _quat(rotation: np.ndarray) -> np.ndarray:
    out = np.zeros(4)
    mujoco.mju_mat2Quat(out, np.asarray(rotation, float).ravel())
    return out
