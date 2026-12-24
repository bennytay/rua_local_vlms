"""`so101.aim_help`: the model says which thing to pick up, where it goes and when; the exact spot is worked out here.

The 2B grasps a fixed distance from a bowl's middle, or at its empty middle, and puts the hand rather than the bowl
over the plate. With this on, its `goto` and `gripper` calls are changed in these cases only (anything else is done
as it says). Whoever reports a result must name it.

1. Empty hand sent down into a bowl: it goes to the bowl's rim, straight down, a jaw on each side of the wall. It
   is always the side nearer the plate (the other one if the arm can't get there), wherever the model aimed: the arm
   carries a wide bowl badly by its far side.
2. Bowl in the hand, sent to somewhere over the plate: the hand goes where the bowl's middle is over the plate's.
   Sent low there, it goes down until the bowl stands; stopping on the plate counts as having arrived.
3. Hand opened over the plate: the bowl is set down first, not dropped.
4. Empty hand sent low over the plate while the bowl stands elsewhere: it goes there, and is told where the bowl is.
5. From a rim or the plate the hand first goes straight up, then sideways.
"""

from __future__ import annotations

import math

import numpy as np

from .session import AROUND_M, Placed, So101Host, off, opening_of

ASIDE_M = 0.01  # less than this isn't sideways
LOW_M = 0.035  # a target less than this above a rim is a way down into the bowl, not one over it
OVER_M = 0.045  # above the rim, where the hand can go sideways
DEEP_M = 0.014  # below the rim, where the jaws grip the wall
STANDS_M = 0.03  # held up at most this much earlier than expected, the bowl stands on the plate


class AimedHost(So101Host):
    """All lengths are the model's (see `session.scale`)."""

    def __init__(self, session, opened, **kwargs):
        self.low = False  # beside a wall: straight up first
        super().__init__(session, opened, **kwargs)

    def _goto(self, xyz=None, *, by=None, pitch=None, yaw=None, roll=None, grip=None, speed=None, dry_run=False):
        plain = dict(pitch=pitch, yaw=yaw, roll=roll, grip=grip, speed=speed)
        if dry_run:
            return super()._goto(xyz, by=by, **plain, dry_run=True)
        # the harness checks and reads the arguments; nothing moves
        aim = np.array(super()._goto(xyz, by=by, **plain, dry_run=True).target, float)
        plate = self._plate()
        if self.holding and self.held and plate and off(aim, plate) < plate.shape.rim_radius + AROUND_M:
            return self._over_plate(aim[2], plate, grip, speed)
        opens = self._width() > 0.5 * self.finger_stroke_m if grip is None else opening_of(grip) > 0.5
        if not self.holding and opens and self._bowl_at(aim) and self.moved:
            self._look_again()  # the last grip may have pushed it
        bowl = None if self.holding or not opens else self._bowl_at(aim)
        if bowl:
            self._call("usual_way", on=True)  # or, far to one side, the hand would have to turn half round to let go
            try:
                at, side = self._rim(bowl, plate)
                out = None if at is None else self._by_way_of(at, max(self._tcp()[2, 3], self._top(bowl) + OVER_M), pitch=90, yaw=0, roll=0, grip=grip, speed=speed)
            finally:
                self._call("usual_way", on=False)
            if out:
                self.low = True
                out.notes.append(f"the hand was put over the bowl's rim, on its {side} side")
                return out
        out = self._by_way_of(aim, aim[2], **plain)
        others = [o for o in self.objects if o.shape.words == "bowl" and plate and off(o, plate) > plate.shape.rim_radius]
        if not self.holding and others and off(aim, plate) < plate.shape.rim_radius and aim[2] < self._top(plate) + LOW_M:
            o = others[0]
            out.notes.append(f"the hand is empty, over the plate; the bowl was seen at ({o.x:.3f}, {o.y:.3f}), its top at {self._top(o):.3f}")
        return out

    def _gripper(self, opening):
        plate = self._plate()
        if self.holding and self.held and plate and opening_of(opening) > 0.05:
            middle = self._tcp()[:3, 3] - self.held[0]
            if off(middle, plate) < plate.shape.rim_radius:
                self._over_plate(self.table_z, plate, None, None)
        return super()._gripper(opening)

    def _plate(self) -> Placed | None:
        return next((o for o in self.objects if o.shape.words == "plate"), self.plate)

    def _top(self, thing: Placed) -> float:
        return self.table_z + thing.shape.height

    def _bowl_at(self, aim: np.ndarray) -> Placed | None:
        """The bowl that a hand sent there would go into."""
        near = [o for o in self.objects if o.shape.words == "bowl" and off(aim, o) < o.shape.rim_radius + AROUND_M
                and aim[2] < self._top(o) + LOW_M]
        return min(near, key=lambda o: off(aim, o), default=None)

    def _rim(self, bowl: Placed, plate: Placed | None) -> tuple[np.ndarray | None, str]:
        first = 1 if (plate.y if plate else 0) > bowl.y else -1
        for side in (first, -first):
            at = np.array([bowl.x, bowl.y + side * bowl.shape.rim_radius, self._top(bowl) - DEEP_M])
            if super()._goto(at, pitch=90, yaw=0, roll=0, dry_run=True).reached:
                return at, "left" if side > 0 else "right"
        return None, ""

    def _over_plate(self, z: float, plate: Placed, grip, speed):
        hand, (pitch, yaw, roll) = self.held
        at = np.array([plate.x, plate.y, self.table_z + plate.shape.floor]) + hand
        angles = dict(pitch=pitch, yaw=yaw, roll=roll, speed=speed)
        down = z < at[2] + plate.shape.height + LOW_M
        if not down:
            at[2] = z
        over = max(self._tcp()[2, 3] if self.low else 0, at[2], self.table_z + hand[2] + plate.shape.height + LOW_M)
        out = self._by_way_of(at, over, **angles)
        out.notes.append("the hand was put where the bowl's middle is over the plate's")
        if down:
            self.low = True
            if out.blocked and out.at[2] - at[2] < STANDS_M:
                out.blocked, out.reached, out.notes = False, True, [out.notes[-1], "the bowl stands on the plate"]
        if grip is not None:
            self._gripper(grip)  # once it is there, not on the way
        return out

    def _by_way_of(self, at: np.ndarray, over: float, **how):
        """To `at`: up if beside a wall, sideways at the height `over`, and there."""
        steps, here = 0, self._tcp()[:3, 3]
        aside = math.dist(here[:2], at[:2]) > ASIDE_M
        if self.low and (aside or at[2] > here[2] + ASIDE_M):
            if aside:
                up = max(over, here[2] + OVER_M)
                steps += super()._goto((*here[:2], up), speed=how["speed"]).steps
            self.low = False
        if aside and over > at[2] + ASIDE_M:
            steps += super()._goto((*at[:2], over), **how).steps
        out = super()._goto(at, **how)
        out.steps += steps
        return out
