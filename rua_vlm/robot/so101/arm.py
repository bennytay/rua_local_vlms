"""Moving the arm: straight lines of the grasp point, the jaws, and stopping when something is in the way.

The servos follow position goals and sag under the arm's weight, so once a motion ends the goals are shifted
until the joints read what was asked. Every motion checks its whole way first and moves nothing if any part
is out of reach; while moving, joints that fall far behind their goals mean the arm is pressing on
something, and it stops there.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

from . import model
from .servos import ServoError

log = logging.getLogger(__name__)

TICK_S = 0.02
ACCEL_S = 0.25  # to reach full speed
JAW_SPEED = math.radians(150)
BEHIND = math.radians(14)  # a joint this far behind its goal for BEHIND_S presses on something
BEHIND_S = 0.3
SAG_MAX = math.radians(7)  # the most the goals are shifted against the arm's weight
RAISED = np.radians([-30, 20, 60])  # lift, elbow, wrist: up out of the way of everything
NEARER = 0.005  # how much closer to itself (m) the arm may pass than at the ends of a motion; `clearance` is cautious
AMONG_THINGS = 0.07  # m above the table
TIP_CLEAR = 0.002  # m kept between the fingertips and the table
ARRIVED_M, SETTLED_M = 0.010, 0.002
SETTLE_S = 1.2
LAID_M = 0.03  # near enough to where it lay to switch off
JAW_BEHIND = math.radians(7)  # the jaw stopped on something
HOLDS = 0.0004  # jaws told to close that stay this much (m, 4 of the servo's ticks) farther apart than when empty hold something
TUG_M, FELT = 0.025, 0.0002  # see `tug`; 2 of the servo's ticks
USUAL_ROLL = math.radians(90)
SQUEEZE = math.radians(12)  # how far past the touch the jaw's goal is set, which is what grips
HOT, LOW_VOLTS = 65.0, 4.5  # deg C; the arm's supply is 5 to 7.4 V, or 12 V


class OutOfReach(RuntimeError):
    """Nothing moved."""


@dataclass(frozen=True)
class Moved:
    reached: bool
    blocked: bool
    off_m: float  # the grasp point's distance from where it was sent


@dataclass
class Limits:
    """In the base's frame (m, m/s, rad/s)."""

    speed: float = 0.12
    joint_speed: float = math.radians(60)
    table_z: float = 0.0  # the fingertips are kept TIP_CLEAR above it
    max_lean: float = math.radians(40)


class Arm:
    def __init__(self, servos, limits: Limits | None = None, camera_in_hand=model.CAMERA_IN_HAND, zero=(0.0,) * 5):
        """`zero`: what calibration found must be added to the servos' five joint angles (rad)."""
        self.servos = servos
        self.zero = np.append(np.asarray(zero, float), 0.0)
        self.limits = limits or Limits()
        self.camera_in_hand = np.asarray(camera_in_hand, float)
        self.sag = np.zeros(5)  # what the goals are shifted by
        self.free_sag = np.zeros(5)  # the same before the hand took hold of something
        self.powered = False
        self.rest = self.joints()  # where it lay when we connected, and is put back
        self.goal = self.rest.copy()  # five joints and the jaw
        self.gripping = False
        self.usual_way = False  # the empty hand is to turn as it is at the start, from where it can carry to either side
        self.closed = model.gap_of(model.jaw_of(0.0))  # the gap the empty jaws read when closed

    # --- reading -----------------------------------------------------------------------------------

    def joints(self) -> np.ndarray:
        return self.servos.read().joints + self.zero

    def gap(self, joints=None) -> float:
        return model.gap_of((self.joints() if joints is None else joints)[5])

    def tool(self, joints=None) -> np.ndarray:
        joints = self.joints() if joints is None else joints
        return model.tool(joints[:5], self.gap(joints))

    def hand(self) -> np.ndarray:
        return model.hand(self.joints()[:5])

    # --- power -------------------------------------------------------------------------------------

    def power_on(self) -> None:
        self.check_health()
        self.servos.power(True)
        self.powered = True
        self.rest = self.joints()
        self.goal = self.rest.copy()

    def power_off(self) -> None:
        self.servos.power(False)
        self.powered = False

    def hold(self) -> None:
        """Stop where the arm is."""
        now = self.joints()
        self.goal[:5] = now[:5]
        if not self.gripping:
            self.goal[5] = now[5]
        self._send(self.goal)

    def check_health(self) -> None:
        reading = self.servos.read()
        if reading.hottest > HOT:
            raise ServoError(f"a servo is at {reading.hottest:.0f} deg C: let the arm cool down")
        if reading.volts < LOW_VOLTS:
            raise ServoError(f"the servos get {reading.volts:.1f} V: check the arm's power supply")

    # --- planning ----------------------------------------------------------------------------------

    def reach(self, pose: np.ndarray, gap: float | None = None) -> model.Reach:
        """Joints for a tool pose, or why there are none. The table counts as out of reach."""
        if pose[2, 3] < self.limits.table_z + model.TIP_BELOW + TIP_CLEAR - 1e-6:
            return model.Reach(None, why="that is below the table's surface")
        now = self.goal[:5].copy()
        if self.usual_way and not self.gripping:
            now[4] = USUAL_ROLL
        found = model.inverse(pose, self.gap() if gap is None else gap, now=now,
                              max_lean=self.limits.max_lean, camera_in_hand=self.camera_in_hand,
                              camera_side=math.copysign(1.0, self.camera_in_hand[1]))
        if self.gripping and found.ok and abs(found.q[4] - now[4]) > math.radians(100):
            # empty jaws are alike either way round, but a bowl held by its rim would swing to the hand's other side
            return model.Reach(None, why="the wrist can't turn that far with something in the hand")
        return found

    def line(self, pose: np.ndarray, gap: float | None = None) -> np.ndarray:
        """The joints (N, 6) along a straight line of the grasp point to `pose`, or OutOfReach."""
        now = self.goal.copy()
        gap_now = self.gap(now) if not self.gripping else self.gap()
        gap_end = gap_now if gap is None else gap
        end = self.reach(pose, gap_end)
        if not end.ok:
            raise OutOfReach(end.why)
        start = model.tool(now[:5], gap_now)
        goal = model.tool(end.q, gap_end)
        if abs(end.q[4] - now[4]) > math.radians(150):  # the other way round: turn by the joints
            return self.swing(np.append(end.q, now[5] if gap is None else model.jaw_of(gap)))
        pitch0, pitch1 = now[1:4].sum(), end.q[1:4].sum()
        n = max(2, int(math.ceil(max(np.linalg.norm(goal[:3, 3] - start[:3, 3]) / 0.008,
                                     np.abs(end.q - now[:5]).max() / math.radians(4)))))
        jaw0, jaw1 = now[5], now[5] if gap is None else model.jaw_of(gap)
        out, q = [], now[:5]
        for s in np.linspace(0, 1, n + 1)[1:]:
            opened = min(1.0, 2 * s)  # the jaws are done by half way
            width = gap_now + opened * (gap_end - gap_now)
            closing = (1 - s) * start[:3, 1] + s * goal[:3, 1] * math.copysign(1.0, float(start[:3, 1] @ goal[:3, 1]) or 1.0)
            point = start[:3, 3] + s * (goal[:3, 3] - start[:3, 3])
            new = model.solve(point, pitch0 + s * (pitch1 - pitch0), closing, width, q)
            if new is None or not model.within_limits(new, 0.0) or np.abs(new - q).max() > 0.6 \
                    or model.clearance(new, self.camera_in_hand) < -NEARER:
                # bent joints can't always follow a straight line; swing there if that stays as high, but not up
                # from among the things on the table
                if start[2, 3] < self.limits.table_z + AMONG_THINGS and np.linalg.norm((goal - start)[:2, 3]) < 0.03:
                    raise OutOfReach("the arm can't go straight up that far from here")
                return self.swing(np.append(end.q, jaw1), floor=min(start[2, 3], goal[2, 3]) - 0.01)
            q = new
            out.append(np.append(q, jaw0 + opened * (jaw1 - jaw0)))
        return np.array(out)

    def swing(self, joints: np.ndarray, floor: float | None = None) -> np.ndarray:
        """The way (N, 6) straight in the joints, over a raised pose if the direct one comes too low."""
        lowest = self.limits.table_z + model.TIP_BELOW + TIP_CLEAR
        floor = lowest if floor is None else max(lowest, floor)
        ends = (self.goal[:5], joints[:5])
        raised = [np.array([end[0], *RAISED, end[4]]) for end in ends]
        # turn the wrist only once the arm is unfolded: folded, the camera would hit it
        for stops in (ends, (ends[0], raised[1], ends[1]), (ends[0], raised[0], raised[1], ends[1])):
            way = []
            for a, b in zip(stops, stops[1:]):
                n = max(2, int(math.ceil(np.abs(b - a).max() / math.radians(4))))
                part = [a + (b - a) * s for s in np.linspace(0, 1, n + 1)]
                low = min(floor, self._lowest(a), self._lowest(b)) - 1e-3
                near = min(model.clearance(a, self.camera_in_hand), model.clearance(b, self.camera_in_hand), 0.0) - NEARER
                if any(self._lowest(q) < low or model.clearance(q, self.camera_in_hand) < near for q in part):
                    break
                way += part[1:]
            else:
                return np.column_stack([np.array(way), np.linspace(self.goal[5], joints[5], len(way) + 1)[1:]])
        raise OutOfReach("the way there comes too close to the table or the arm itself")

    @staticmethod
    def _lowest(q) -> float:
        return float(model.tool(q, 0.0)[2, 3])

    # --- moving ------------------------------------------------------------------------------------

    def goto(self, pose: np.ndarray, gap: float | None = None, speed: float | None = None) -> Moved:
        return self.follow(self.line(pose, gap), speed)

    def follow(self, way: np.ndarray, speed: float | None = None) -> Moved:
        """Drive through these joints, slowing at both ends, and settle on the last."""
        self.check_health()
        speed = self.limits.speed if speed is None else min(speed, self.limits.speed)
        share = speed / self.limits.speed
        points = np.vstack([self.goal, way])
        if self.gripping:
            points[:, 5] = self.goal[5]
        place = np.array([model.tool(p[:5], model.gap_of(p[5]))[:3, 3] for p in points])
        step = np.maximum.reduce([np.linalg.norm(np.diff(place, axis=0), axis=1) / speed,
                                  np.abs(np.diff(points[:, :5], axis=0)).max(axis=1) / (self.limits.joint_speed * share),
                                  np.abs(np.diff(points[:, 5])) / JAW_SPEED])
        clock = np.concatenate([[0.0], np.cumsum(step)])  # seconds at full speed
        length = clock[-1]
        ramp = min(ACCEL_S, length)
        before, behind_since = self.goal.copy(), None
        start = self.servos.now()
        while True:
            t = self.servos.now() - start
            done = _eased(t, length, ramp)
            goal = np.array([np.interp(done, clock, points[:, k]) for k in range(6)])
            self._send(goal)
            now = self.joints()
            if np.abs(goal[:5] - now[:5]).max() > BEHIND:
                behind_since = t if behind_since is None else behind_since
                if t - behind_since > BEHIND_S:
                    self.goal = goal
                    return self._stopped(points[-1], before)
            else:
                behind_since = None
            if done >= length:
                break
            self.servos.sleep(TICK_S)
        self.goal = points[-1].copy()
        return self._settle(before)

    def _send(self, goal: np.ndarray) -> None:
        self.servos.write(np.append(goal[:5] + self.sag, goal[5]) - self.zero)

    def _off(self, target: np.ndarray, now: np.ndarray) -> float:
        # both with the asked gap: how far the jaws are is not the arm's error
        gap = model.gap_of(target[5])
        return float(np.linalg.norm(model.tool(target[:5], gap)[:3, 3] - model.tool(now[:5], gap)[:3, 3]))

    def _settle(self, before: np.ndarray) -> Moved:
        """Shift the goals until the arm, sagging, is where it was sent."""
        start, sag, off, still = self.servos.now(), self.sag.copy(), math.inf, None
        while self.servos.now() - start < SETTLE_S:
            self.servos.sleep(0.06)
            now = self.joints()
            off = self._off(self.goal, now)
            moving = still is None or np.abs(now[:5] - still).max() > math.radians(0.3)
            still = now[:5].copy()
            if off < SETTLED_M and not moving:
                break
            if not moving:
                self.sag = np.clip(self.sag + 0.6 * (self.goal[:5] - now[:5]), -SAG_MAX, SAG_MAX)
                self._send(self.goal)
        if off > ARRIVED_M:
            self.sag = sag
            return self._stopped(self.goal.copy(), before)
        return Moved(True, False, off)

    def _stopped(self, target: np.ndarray, before: np.ndarray) -> Moved:
        """Stay where the arm got to, without pressing on."""
        now = self.joints()
        self.goal[:5] = now[:5]
        self._send(self.goal)
        self.servos.sleep(0.2)
        off = self._off(target, self.joints())
        log.info("stopped %.0f mm from the target", 1000 * off)
        return Moved(False, True, off)

    # --- the jaws ----------------------------------------------------------------------------------

    def grip(self, gap: float) -> float:
        """Open or close to `gap` about the grasp point, stopping on whatever is between the jaws.
        Returns the gap they end at."""
        now = self.joints()
        start_gap = self.gap(now)
        if self.gripping:
            # Set down, what it holds pushes back, and settling pushed against that: let go without springing
            self.goal[:5], self.sag = now[:5], self.free_sag.copy()
        else:
            self.free_sag = self.sag.copy()
        self.gripping = False
        # the plan keeps the grasp point where it was meant to be, not where the jaws' slack puts it
        tool = model.tool(self.goal[:5], start_gap)
        pitch, q = self.goal[1:4].sum(), self.goal[:5].copy()
        closing = gap < start_gap
        steps = max(2, int(abs(gap - start_gap) / 0.002))
        for width in np.linspace(start_gap, gap, steps + 1)[1:]:
            new = model.solve(tool[:3, 3], pitch, tool[:3, 1], width, q)
            if new is not None and model.within_limits(new, 0.0):
                q = new
            self.goal = np.append(q, model.jaw_of(width))
            self._send(self.goal)
            self.servos.sleep(max(TICK_S, abs(gap - start_gap) / steps / 0.09))
            now = self.joints()
            if closing and now[5] - self.goal[5] > JAW_BEHIND:
                return self._squeeze(self._bring_other(tool, pitch, now), pitch, self.joints())
        still = now[5]
        for _ in range(25):
            self.servos.sleep(0.06)
            now = self.joints()
            if abs(now[5] - still) < math.radians(0.3):
                break
            still = now[5]
        if closing and self.gap(now) > max(gap + 0.003 if gap > self.closed else 0.0, self.closed + HOLDS):
            return self._squeeze(tool, pitch, now)
        return self.gap(now)

    def _bring_other(self, tool: np.ndarray, pitch: float, now: np.ndarray) -> np.ndarray:
        """The moving jaw met something. If the grasp was off its middle, the other jaw isn't there yet: a bowl's rim
        was only leaned on, and stayed behind. So the hand comes along until the jaws can't close any further.
        Returns the grasp's new place."""
        tool, width, q = tool.copy(), self.gap(now), self.goal[:5].copy()
        while width > 0.004:
            width -= 0.002
            place = tool[:3, 3] + 0.001 * tool[:3, 1]  # the moving jaw stays where it is
            new = model.solve(place, pitch, tool[:3, 1], width, q)
            if new is None or not model.within_limits(new, 0.0):
                break
            q, tool[:3, 3] = new, place
            self.goal = np.append(q, model.jaw_of(width))
            self._send(self.goal)
            self.servos.sleep(0.04)
            if self.joints()[5] - self.goal[5] > JAW_BEHIND:
                break
        return tool

    def _squeeze(self, tool: np.ndarray, pitch: float, now: np.ndarray) -> float:
        """Something is between the jaws: centre on it and keep pressing."""
        width = self.gap(now)
        q = model.solve(tool[:3, 3], pitch, tool[:3, 1], width, self.goal[:5])
        if q is not None:
            self.goal[:5] = q
        self.goal[5] = now[5] - SQUEEZE
        self.gripping = True
        self._send(self.goal)
        self.servos.sleep(0.3)
        return self.gap()

    def tug(self) -> bool:
        """The jaws closed and read as empty, but a thin wall reads almost the same: once dragged a bowl along
        unnoticed. Lifted a little, a wall presses them apart. If so they grip it, and either way the hand goes back.
        Rather once too often than not: carrying nothing does no harm."""
        low = self.goal.copy()
        up = self.tool(low)
        up[2, 3] += TUG_M
        try:
            self.follow(self.line(up))
        except OutOfReach:
            return False
        now = self.joints()
        held = self.gap(now) > self.closed + FELT
        if held:
            self._squeeze(self.tool(self.goal), self.goal[1:4].sum(), now)
        back = self.tool(self.goal)
        back[2, 3] -= TUG_M
        self.follow(self.line(back))
        return held

    def learn_closed(self) -> None:
        """Close the empty jaws and note what they read, which differs a little from arm to arm."""
        self.grip(0.0)
        gap = self.gap()
        self.gripping = False
        if gap > 0.008:
            raise ServoError(f"the jaws don't close ({1000 * gap:.0f} mm apart): is something between them?")
        self.closed = gap

    # --- the end -----------------------------------------------------------------------------------

    def park(self) -> None:
        """Back to where the arm lay when it was switched on, then let go."""
        self.gripping = False
        here = self.joints()
        self.goal[5] = here[5]
        moved = self.follow(self.swing(self.rest))
        if not moved.reached and moved.off_m > LAID_M:  # lying on something, it is held up a little there
            raise ServoError("the arm could not get back to where it lay: something is in its way")
        self.power_off()


def _eased(t: float, length: float, ramp: float) -> float:
    """How far along (s at full speed) after `t` s, speeding up and slowing down evenly over `ramp`."""
    if length <= 0:
        return length
    total = length + ramp
    if t >= total:
        return length
    if t < ramp:
        return t * t / (2 * ramp)
    if t > total - ramp:
        return length - (total - t) ** 2 / (2 * ramp)
    return t - ramp / 2
