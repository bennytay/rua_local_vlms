"""The real arm behind the requests Fast-RUA's harness sends to its simulator.

Same operations, same replies (rua_harness.benches.armserver), answered in this process. Positions cross
here between the arm's own frame and the one the model works in, which is shifted so that the table and the
work area have the coordinates they had in training, and shrunk if the bowl is wider than the one there. Steps are counted as the simulator would count the
same motion, whatever time the arm takes.
"""

from __future__ import annotations

import logging
import math

import cv2
import numpy as np

from .. import harness  # noqa: F401  (puts rua_harness on the path)

from rua_harness.benches.arm import rotation, rotvec  # isort: skip
from rua_harness.benches.pose import rotation_of  # isort: skip
from rua_harness.benches.session import SimError, SimRefused  # isort: skip

from . import model
from .arm import FELT, HOLDS, Arm, OutOfReach
from .calibrate import Calibration
from .camera import CV_TO_GL, CameraError, View, covered, looking
from .look import Area, best_look, picture, rims_seen
from .servos import ServoError

log = logging.getLogger(__name__)

SIM_SPEED, SIM_TURN, SIM_STEP_S = 0.25, math.radians(60), 0.05
SETTLE_STEPS, GRIP_STEPS = 6, 12
HOME = (0.22, 0.0, 0.085)  # the grasp point above the table, the hand straight down
WRIST_FOV = math.radians(75)  # LIBERO's wrist camera
LOOK_JAW = 0.0  # the jaws nearly closed, so that they hide less
LOWEST_CLAMP_M = 0.06  # a point too high to reach is lowered, but not below this above the table
TUG_BELOW_M = 0.08  # above the table: higher there is nothing to grip
CLEAR_M = 0.11  # from here down it isn't lowered below where the hand is: things on the table may be in the way


class So101Server:
    def __init__(self, arm: Arm, camera, calibration: Calibration, area: Area, *, model_table_z: float,
                 shift_x: float = 0.0, scale: tuple[float, float] = (1.0, 1.0)):
        self.arm, self.camera, self.cal, self.area = arm, camera, calibration, area
        # a metre is this many to the model, along the table and up; the work area's middle stays where it is
        self.scale = np.array([scale[0], scale[0], scale[1]])
        self.shift = np.array([shift_x + (1 - scale[0]) * area.middle[0], 0.0, model_table_z - scale[1] * calibration.table_z])
        self.look_joints = np.asarray(calibration.look, float)
        self.like = rotation_of(90.0, 0.0, 0.0)  # which way round the hand was last asked to be
        self.table_colour = None
        self.came_from: list[np.ndarray] = []
        self.watched = area  # what the look is aimed at
        self.last_look: View | None = None
        self.stopped = False  # it ends here, whether or not it succeeded
        self.steps, self.horizon, self.success = 0, 0, False
        self.seconds = 0.0  # the harness reads it; time in here is the arm's, not a simulator's

    # --- the harness's side ------------------------------------------------------------------------

    def call(self, op: str, **args) -> dict:
        try:
            reply = getattr(self, "op_" + op)(**args)
        except (ServoError, CameraError) as exc:
            raise SimError(str(exc), self.status()) from exc
        return {"ok": True, "status": self.status(), **reply}

    def close(self) -> None:
        """The episode is over. The arm stays switched on: whoever connected it parks it."""

    def status(self) -> dict:
        return {"step": self.steps, "horizon": self.horizon, "success": self.success,
                "over": self.success or self.stopped or self.steps >= self.horizon}

    # --- frames ------------------------------------------------------------------------------------

    def to_model(self, pose: np.ndarray) -> np.ndarray:
        out = np.array(pose, float)
        out[:3, 3] = self.scale * out[:3, 3] + self.shift
        return out

    def to_arm(self, pose) -> np.ndarray:
        out = np.array(pose, float)
        if out.shape != (4, 4) or not np.isfinite(out).all():
            raise SimRefused("a pose is a finite 4x4 matrix")
        out[:3, 3] = (out[:3, 3] - self.shift) / self.scale
        return out

    def proprio(self) -> dict:
        joints = self.arm.joints()
        tool = self.to_model(self.arm.tool(joints))
        tool[:3, :3] = model.same_way(tool[:3, :3], self.like)
        return {"tcp": tool, "width": self.width(self.arm.gap(joints)), "joints": joints[:5]}

    def width(self, gap: float) -> float:
        width = max(0.0, gap - self.arm.closed)  # 0 is closed on nothing, as in the simulator
        # what was felt between the jaws stays held, however thin it reads, until they meet
        return max(width, 1.01 * HOLDS) if self.arm.gripping and width > FELT else width

    def _reply(self, result: dict) -> dict:
        now = self.proprio()
        row = np.concatenate([[self.steps], now["tcp"][:3, 3], rotvec(now["tcp"][:3, :3]), [now["width"]]])
        return {"result": result, "proprio": now, "log": row[None]}

    # --- operations --------------------------------------------------------------------------------

    def op_open(self, instruction: str, horizon: int, spare: int = 0, **_) -> dict:
        self.steps, self.horizon, self.success, self.stopped = 0, horizon + spare, False, False
        if not self.arm.powered:
            self.arm.power_on()
        self._lift()
        self.arm.learn_closed()
        self.arm.grip(model.STROKE)
        self._home()
        return {"facts": {"instruction": instruction, "horizon": horizon, "robot": "SO101", "environment": "so101"},
                "start": self.proprio(), "level": -1.0}

    def op_state(self) -> dict:
        return {"proprio": self.proprio()}

    def _plan(self, pose: np.ndarray, gap: float | None):
        """(joints on the way, pose it ends at, what the harness wants to know about reach)."""
        why, table = "", self.cal.table_z
        here = self.arm.tool(self.arm.goal)[2, 3]
        lowest = max(table + LOWEST_CLAMP_M, min(here, pose[2, 3], table + CLEAR_M))
        pose = pose.copy()
        while True:
            try:
                way = self.arm.line(pose, gap)
                return way, pose, {"ok": True}
            except OutOfReach as exc:
                why = why or str(exc)
            # the arm is short: going "10 cm up" ends as high as it gets
            pose[2, 3] -= 0.01
            if pose[2, 3] < lowest:
                return None, pose, {"ok": False, "why": why}

    def op_goto(self, pose, grip=None, dry_run: bool = False, speed=None) -> dict:
        asked = self.to_arm(pose)
        gap = None if grip is None else float(grip) * model.STROKE
        way, _, reach = self._plan(asked, gap)
        if way is None or dry_run:
            return self._reply({"moved": False, "dry_run": bool(dry_run), "reach": reach})
        self.like = asked[:3, :3]
        before = self.arm.tool()
        if gap is not None:
            self.arm.gripping = False
        moved = self.arm.follow(way, None if speed is None else float(speed))
        if gap is not None and gap < 0.01:
            self.arm.grip(gap)  # closing on the way: finish by touch
        return self._reply({"moved": True, "reach": reach, **self._arrived(moved, before, asked)})

    def _arrived(self, moved, before: np.ndarray, asked: np.ndarray) -> dict:
        after = self.arm.tool()
        far = float(np.linalg.norm((after - before)[:3, 3] * self.scale))  # as the model sees it
        turn = model.angle_between(before[:3, :3], after[:3, :3])
        steps = math.ceil(max(far / SIM_SPEED, turn / SIM_TURN) / SIM_STEP_S) + SETTLE_STEPS
        self.steps += steps
        return {"steps": steps, "reached": moved.reached, "blocked": moved.blocked,
                "err_m": float(np.linalg.norm(after[:3, 3] - asked[:3, 3])),
                "err_deg": math.degrees(model.angle_between(model.same_way(after[:3, :3], asked[:3, :3]), asked[:3, :3]))}

    def op_arc(self, center, axis, angle, grip=None, dry_run: bool = False, speed=None) -> dict:
        axis = np.asarray(axis, float) / np.linalg.norm(axis)
        center = (np.asarray(center, float) - self.shift) / self.scale
        start = self.arm.tool(self.arm.goal)
        start[:3, :3] = model.same_way(start[:3, :3], self.like)

        def at(share: float) -> np.ndarray:
            turn, pose = rotation(axis * float(angle) * share), np.eye(4)
            pose[:3, :3], pose[:3, 3] = turn @ start[:3, :3], center + turn @ (start[:3, 3] - center)
            return pose

        pieces = [at(s) for s in np.linspace(0, 1, max(2, math.ceil(abs(float(angle)) / math.radians(10))) + 1)[1:]]
        for pose in pieces:
            reach = self.arm.reach(pose)
            if not reach.ok:
                break
        result = {"moved": False, "dry_run": bool(dry_run), "reach": {"ok": reach.ok, "why": reach.why},
                  "end": self.to_model(pieces[-1])}
        if not reach.ok or dry_run:
            return self._reply(result)
        if grip is not None:
            self.arm.grip(float(grip) * model.STROKE)
        before = self.arm.tool()
        for pose in pieces:
            try:
                moved = self.arm.goto(pose, None, None if speed is None else float(speed))
            except OutOfReach as exc:
                raise SimRefused(f"the arc stopped part of the way: {exc}") from exc
            if moved.blocked:
                break
        self.like = pieces[-1][:3, :3]
        return self._reply({**result, "moved": True, **self._arrived(moved, before, pieces[-1])})

    def home_pose(self) -> np.ndarray:
        pose = np.eye(4)
        pose[:3, :3] = rotation_of(90.0, 0.0, 0.0)
        pose[:3, 3] = (HOME[0], HOME[1], HOME[2] + self.cal.table_z)
        return pose

    def _home(self):
        reach = self.arm.reach(self.home_pose())
        if not reach.ok:
            raise ServoError(f"the arm can't take its start pose ({reach.why}): is the calibration right?")
        self._lift()
        return self.arm.follow(self.arm.swing(np.append(reach.q, self.arm.goal[5])))

    def _lift(self, by: float = 0.06) -> None:
        """Straight up a little, if the hand is low and can."""
        up = self.arm.tool(self.arm.goal)
        if up[2, 3] > self.cal.table_z + 0.08:
            return
        up[2, 3] += by
        way, _, _ = self._plan(up, None)
        if way is not None:
            self.arm.follow(way)

    def op_home(self) -> dict:
        before, goal = self.arm.tool(), self.home_pose()
        self.like = goal[:3, :3]
        done = self._arrived(self._home(), before, goal)
        return self._reply({"moved": True, "steps": done["steps"], "blocked": done["blocked"], "home_m": done["err_m"],
                            "home_deg": done["err_deg"], "goal": self.to_model(goal)})

    def op_gripper(self, opening) -> dict:
        width = self.width(self.arm.grip(float(opening) * model.STROKE))
        low = self.arm.tool(self.arm.goal)[2, 3] < self.cal.table_z + TUG_BELOW_M
        if float(opening) < 0.01 and not self.arm.gripping and low and self.arm.tug():
            width = self.width(self.arm.gap())
        self.steps += GRIP_STEPS
        level = 1.0 - 2.0 * float(opening)
        return self._reply({"width": width, "level": level, "goal": level, "steps": GRIP_STEPS})

    def op_usual_way(self, on: bool) -> dict:
        self.arm.usual_way = on
        return {}

    def op_wait(self, n) -> dict:
        self.arm.servos.sleep(int(n) * SIM_STEP_S)
        self.steps += int(n)
        return self._reply({"steps": int(n)})

    def op_done(self, sure: bool = True) -> dict:
        self.success, self.stopped = sure, True
        return {}

    # --- pictures ----------------------------------------------------------------------------------

    def _picture(self, name: str, view: View, hand: np.ndarray, jaw: float) -> dict:
        robot = covered(view, hand, model.hand_parts(jaw)) | ~view.seen
        size = view.seen.shape[0]
        # what the lens doesn't reach: the table's colour rather than black, which looks like a thing
        rim = view.seen & ~robot & (cv2.erode(view.seen.astype(np.uint8), np.ones((31, 31), np.uint8), borderValue=1) == 0)
        if rim.any() and (name == "agentview" or self.table_colour is None):
            self.table_colour = np.median(view.image[rim], axis=0)  # the work area's edge: dishes can fill most of its middle
        view.image[~view.seen] = 128 if self.table_colour is None else self.table_colour
        return {"obs": {"step": self.steps, "images": {name: view.image}, "robot": {name: robot}, "cameras": {name: {
            "focal": view.k[0, 0], "k": view.k, "pose": self.to_model(view.pose @ CV_TO_GL), "width": size,
            "height": size}}}}

    def op_observe(self, cams=("wrist",), robot_mask: bool = True) -> dict:
        """What the gripper camera sees now, as a plain camera turned the way the harness describes `wrist`."""
        joints = self.arm.joints()
        hand = model.hand(joints[:5])
        raw = self.camera.read()
        pose = self.cal.eye.pose(hand)
        up = model.same_way(self.arm.tool(joints)[:3, :3], self.like)[:, 2]
        rotation_ = looking(pose[:3, 2] * self.scale, np.zeros(3), up)
        return self._picture("wrist", self.cal.eye.view(raw, hand, rotation_, WRIST_FOV, stretch=self.scale), hand, joints[5])

    def op_look(self) -> dict:
        """Up to where the camera sees the whole work area, and a picture. Uses no steps. `op_back` ends it."""
        if not self.came_from:
            self.came_from = [self.arm.goal.copy()]
            self._lift()
            self.came_from.insert(0, self.arm.goal.copy())
        try:
            self._must(self.arm.follow(self.arm.swing(np.append(self.look_joints, LOOK_JAW))))
            self.arm.servos.sleep(0.3)  # shaking
            joints = self.arm.joints()
            hand, raw = model.hand(joints[:5]), self.camera.read()
        except OutOfReach as exc:
            raise ServoError(f"the arm can't go and look: {exc}") from exc
        self.last_look = picture(self.cal.eye, raw, hand, self.watched, self.scale)
        return self._picture("agentview", self.last_look, hand, joints[5])

    def op_watch(self, dishes) -> dict:
        """After a look: if the picture's edge cut off one of these dishes (the model's x, y, height of the rim and its
        radius), the next looks are aimed at them. A dish cut off is placed less well: on the real arm 1.7 cm wrong."""
        turn = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        rims = [(np.column_stack([x + r * np.cos(turn), y + r * np.sin(turn), np.full(48, z)]) - self.shift) / self.scale
                for x, y, z, r in dishes]
        if not rims or rims_seen(self.last_look, rims) >= 0.98:
            return {"moved": False}
        low, high = np.concatenate(rims).min(axis=0) - 0.02, np.concatenate(rims).max(axis=0) + 0.02
        if len(dishes) < 2:  # the other one may be anywhere
            (x0, x1), (y0, y1) = self.area.x, self.area.y
            low, high = np.minimum(low, (x0, y0, 0)), np.maximum(high, (x1, y1, 0))
        area = Area((float(low[0]), float(high[0])), (float(low[1]), float(high[1])), self.area.z)
        joints, _ = best_look(self.cal.eye, area)
        hand, blank = model.hand(joints), np.zeros((self.cal.eye.lens.size[1], self.cal.eye.lens.size[0], 3), np.uint8)
        if rims_seen(picture(self.cal.eye, blank, hand, area, self.scale), rims) < rims_seen(self.last_look, rims) + 0.02:
            return {"moved": False}
        self.watched, self.look_joints = area, joints
        return {"moved": True}

    def op_back(self) -> dict:
        """To where the hand was before it went to look."""
        try:
            for joints in self.came_from:
                self._must(self.arm.follow(self.arm.swing(joints)))
        except OutOfReach as exc:
            raise ServoError(f"the arm can't go back from looking: {exc}") from exc
        self.came_from = []
        return {"proprio": self.proprio()}

    def leave(self) -> None:
        """Up and away from the things on the table, before the arm lies down."""
        try:
            self._lift()
            self.arm.follow(self.arm.swing(np.append(self.look_joints, self.arm.goal[5])))
        except OutOfReach as exc:
            log.warning("the arm lies down from where it is: %s", exc)

    @staticmethod
    def _must(moved) -> None:
        if moved.blocked:
            raise ServoError(f"something was in the way while going to look ({1000 * moved.off_m:.0f} mm short)")
