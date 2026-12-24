"""Calibration without a printed sheet: on the plate that is used anyway.

The switched-off arm's fingertips are put on the table a few times, which gives the table's height. Then the hand
is held still above the plate in different places, and SAM 3 outlines the plate in each picture. Its rim is a
circle of known size at a known height, and the joints say how the hand moved in between: enough to find the
camera's place on the hand, its lens and the joints' zeros, starting from what their makers say about them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from . import model
from .calibrate import Calibration, Collector, _least_squares, _pose, _vector
from .camera import Eye, Lens

MIN_SHOTS, SHOTS = 12, 16
TURNED, TIPPED = math.radians(60), math.radians(20)  # the least by which the poses must differ
SIZE_OFF = (0.5, 1.7)  # an outline whose size, by the maker's figures, is this far from the plate's is no plate
ROUND_M = 0.015  # and nor is one this far from round
ANGLE = math.radians(0.35)  # the joints' slack moves whole pictures by about this
STRAY_M = 0.004  # pixels farther than this from the rim count less: a finger, a shine
TOUCH_M = 0.0015
RULER_M = 0.0007
WALL_SEEN = 0.05  # slope of a ray against the wall from which on it may be the wall that is seen, not the rim
LENS_OFF = np.array([250, 250, 40, 40, 0.03, 0.02])  # how far a lens is from the usual one's: focus, middle, bends; for 1920 across
MOUNT_OFF = np.array([*[math.radians(5)] * 3, *[0.006] * 3])
ZERO_OFF = math.radians(4)
FOCUS = (0.0, -0.25, 0.3, 0.7)  # lenses to start from, as shares of the usual one's focal length more or less
TOUCH_OFF_M = 0.008  # the plate and the touches disagree by more: something was measured wrong


@dataclass(frozen=True)
class Outline:
    joints: np.ndarray  # five, as the servos say
    jaw: float
    pixels: np.ndarray  # (N, 2) of the raw picture on the plate's rim


def lowest(joints: np.ndarray, jaw: float) -> float:
    """How high (m) above the arm's base the fingertips' lowest point is."""
    hand = model.hand(joints)
    return min(float((part @ hand[:3, :3].T + hand[:3, 3])[:, 2].min()) for part in model.hand_parts(jaw))


def _on_rim(pixels: np.ndarray, eye: Eye, hand: np.ndarray, height: float) -> tuple[np.ndarray, np.ndarray]:
    """Where rays through the pixels meet the level of the rim (x, y), and how far (m) along them."""
    camera = eye.pose(hand)
    rays = eye.lens.rays(pixels) @ camera[:3, :3].T
    far = (height - camera[2, 3]) / np.minimum(rays[:, 2], -1e-3)
    return camera[:2, 3] + rays[:, :2] * far[:, None], far


def _circle(points: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Middle, radius and typical distance from it."""
    a = np.column_stack([2 * points, np.ones(len(points))])
    x, y, c = np.linalg.lstsq(a, (points**2).sum(axis=1), rcond=None)[0]
    radius = math.sqrt(max(c + x * x + y * y, 0.0))
    away = np.linalg.norm(points - [x, y], axis=1)
    return np.array([x, y]), radius, float(np.median(np.abs(away - radius)))


def middle_of(pixels: np.ndarray, eye: Eye, hand: np.ndarray, rim: float, height: float) -> np.ndarray:
    """Where (x, y) a plate stands whose rim, of this radius, is at `height` and seen in these pixels. A part of
    the rim is enough, as its radius is known; a handle or a finger counts little."""
    points = _on_rim(pixels, eye, hand, height)[0]
    middle = (points.min(axis=0) + points.max(axis=0)) / 2
    for _ in range(50):
        away = points - middle
        distance = np.linalg.norm(away, axis=1).clip(1e-6)
        off = distance - rim
        weight = 1 / np.maximum(1.0, np.abs(off) / 0.002)
        weight = weight * np.where(_wall_hidden(points, middle, eye.pose(hand)[:3, 3], height), 1.0, 0.1)
        step = np.linalg.lstsq(away / distance[:, None] * weight[:, None], off * weight, rcond=None)[0]
        middle = middle + step
        if np.linalg.norm(step) < 1e-5:
            break
    return middle


def _clear_of_hand(pixels: np.ndarray, eye: Eye, jaw: float, grow: float) -> np.ndarray:
    shadow = np.zeros((eye.lens.size[1], eye.lens.size[0]), np.uint8)
    for part in model.hand_parts(jaw):
        at = eye.lens.pixels((part - eye.in_hand[:3, 3]) @ eye.in_hand[:3, :3])
        at = at[np.isfinite(at).all(axis=1)]
        if len(at) >= 3:
            cv2.fillConvexPoly(shadow, cv2.convexHull(at.astype(np.float32)).astype(np.int32), 1)
    away = cv2.distanceTransform(1 - shadow, cv2.DIST_L2, 5)
    at = np.rint(pixels).astype(int)
    return away[at[:, 1], at[:, 0]] > grow


def _wall_hidden(points: np.ndarray, middle: np.ndarray, camera: np.ndarray, height: float) -> np.ndarray:
    """Where the outline is the rim for sure. On the side toward the camera the plate's wall shows below its rim,
    and the outline is that of the wall."""
    ray, out = points - camera[:2], points - middle
    toward = -(ray * out).sum(axis=1) / np.maximum(np.linalg.norm(out, axis=1), 1e-9)
    return toward / (camera[2] - height) < WALL_SEEN


def find_plate(masks: list[np.ndarray], joints: np.ndarray, jaw: float, rim: float, height: float,
               eye: Eye, known: bool = True) -> np.ndarray | None:
    """The rim's pixels from the first of SAM 3's outlines that is the plate, or None. `known`: the camera
    is where `eye` says, not only about there."""
    w, h = eye.lens.size
    grain = w / 1920
    for mask in masks:
        edges, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not edges:
            continue
        at = max(edges, key=cv2.contourArea).reshape(-1, 2).astype(float)
        at = at[(at > 4).all(axis=1) & (at[:, 0] < w - 5) & (at[:, 1] < h - 5)]
        at = at[_clear_of_hand(at, eye, jaw, grain * (15 if known else 60))] if len(at) else at
        if len(at) < 200 * grain:
            continue
        points, far = _on_rim(at, eye, model.hand(joints), height)
        middle, radius, off = _circle(points)
        around = np.unique(np.floor(np.degrees(np.arctan2(*(points - middle).T)) / 30))
        if off < ROUND_M and SIZE_OFF[0] < radius / rim < SIZE_OFF[1] and len(around) >= 6:  # half of it all round
            return at[np.linspace(0, len(at) - 1, 240).astype(int)]
    return None


# x: camera in hand (6), the plate's middle (2), the table's height, zeros of lift, elbow and wrist (3), the lens (6),
# how much wider the plate looks than the ruler said
def _parts(x: np.ndarray, size) -> tuple[Eye, np.ndarray]:
    nominal = Lens.nominal(size)
    v = np.array([nominal.k[0, 0], nominal.k[1, 1], nominal.k[0, 2], nominal.k[1, 2], *nominal.d[:2]])
    v += x[12:18] * LENS_OFF * ([size[0] / 1920] * 4 + [1, 1])
    v[1] = v[0] * (1 + 0.01 * x[13])  # the picture's points are as good as square
    lens = Lens(np.array([[v[0], 0, v[2]], [0, v[1], v[3]], [0, 0, 1.0]]), np.array([v[4], v[5], 0.0, 0.0]), size)
    return Eye(lens, _pose(x[:6])), np.array([0.0, *x[9:12], 0.0])


def _fit(shots: list[Outline], touches: list[tuple[np.ndarray, float]], rim: float, height: float, start: Eye,
         x: np.ndarray | None = None) -> np.ndarray:
    mount, size, given = _vector(start.in_hand), start.lens.size, x

    def residuals(x):
        eye, zero = _parts(x, size)
        out = []
        for s in shots:
            points, far = _on_rim(s.pixels, eye, model.hand(s.joints + zero), x[8] + height)
            off = np.linalg.norm(points - x[6:8], axis=1) - rim - x[18]
            off *= np.sqrt(np.minimum(1.0, STRAY_M / np.maximum(np.abs(off), 1e-9)))
            out.append(off / np.abs(far) / (ANGLE * math.sqrt(len(off))))
        out.append([(lowest(q + zero, jaw) - x[8]) / TOUCH_M for q, jaw in touches])
        out += [(x[:6] - mount) / MOUNT_OFF, x[9:12] / ZERO_OFF, x[12:18], [x[18] / RULER_M]]
        return np.nan_to_num(np.concatenate(out), nan=50.0)

    if given is not None:
        return _least_squares(residuals, given, sure=len(touches) + 16)
    table = float(np.mean([lowest(q, jaw) for q, jaw in touches])) if touches else 0.0
    best, least = None, math.inf
    for focus in FOCUS:
        x = np.concatenate([mount, [0, 0], [table], np.zeros(10)])
        x[12] = focus * 1232 / LENS_OFF[0]
        eye, _ = _parts(x, size)
        x[6:8] = np.median([middle_of(s.pixels, eye, model.hand(s.joints), rim, table + height) for s in shots], axis=0)
        x = _least_squares(residuals, x, sure=len(touches) + 16)  # or it would move the camera half a metre away
        off = residuals(x)
        cost = float(off @ off)
        if cost < least:
            best, least = x, cost
    return best


def _middles(shots: list[Outline], x: np.ndarray, rim: float, height: float, size) -> np.ndarray:
    """How far (m) from its fitted place each picture puts the plate."""
    eye, zero = _parts(x, size)
    return np.array([np.linalg.norm(middle_of(s.pixels, eye, model.hand(s.joints + zero), rim, x[8] + height) - x[6:8])
                     for s in shots])


def calibrate_on_plate(shots: list[Outline], touches: list[tuple[np.ndarray, float]], rim: float, height: float,
                       start: Eye) -> Calibration:
    """`start`: the camera's place and lens by its maker's figures."""
    size = start.lens.size
    if len(shots) < MIN_SHOTS:
        raise ValueError(f"{len(shots)} pictures of the plate: at least {MIN_SHOTS} are needed")
    x, cleaned = _fit(shots, touches, rim, height, start), shots
    for stray in (0.012, 0.004):
        # now that it is known where the hand is in the picture, leave out what isn't the rim after all
        eye, zero = _parts(x, size)
        cleaned = []
        for s in shots:
            points, _ = _on_rim(s.pixels, eye, model.hand(s.joints + zero), x[8] + height)
            off = np.linalg.norm(points - np.median(points, axis=0), axis=1)
            for _ in range(3):  # the circle through what is left
                middle, radius, _ = _circle(points[off < np.inf])
                away = np.abs(np.linalg.norm(points - middle, axis=1) - radius)
                off = np.where(away < max(stray, np.median(away)), away, np.inf)
            camera = eye.pose(model.hand(s.joints + zero))[:3, 3]
            good = np.isfinite(off) & _wall_hidden(points, middle, camera, x[8] + height) & _clear_of_hand(s.pixels, eye, s.jaw, 15 * size[0] / 1920)
            if good.sum() >= 60:
                cleaned.append(Outline(s.joints, s.jaw, s.pixels[good]))
        if len(cleaned) < MIN_SHOTS:
            raise ValueError("the plate's outline isn't round in most pictures: is it the one in configs/so101.yaml, and alone?")
        x = _fit(cleaned, touches, rim, height, start)
    # each picture in turn left out of the fit, and the plate placed by it
    misses = 1000 * np.array([_middles([s], _fit([o for o in cleaned if o is not s], touches, rim, height, start, x), rim, height, size)[0]
                              for s in cleaned])
    eye, zero = _parts(x, size)
    off = max((abs(lowest(q + zero, jaw) - x[8]) for q, jaw in touches), default=0.0)
    if off > TOUCH_OFF_M:
        raise ValueError(f"the fingertips' touches and the plate disagree about the table by {1000 * off:.0f} mm: check the "
                         "plate's size in configs/so101.yaml, and touch the table itself")
    return Calibration(eye, zero, float(x[8]), float(np.median(misses)), float(np.percentile(misses, 95)))


class PlateCollector(Collector):
    """Takes an outline whenever the arm is held still somewhere new with the plate in view."""

    thing = "plate"

    def __init__(self, servos, camera, segment, rim: float, height: float, start: Eye, say=print):
        """`height`: of the rim above the arm's base."""
        super().__init__(servos, camera, 0.0, say)
        self.asked = ""
        self.segment, self.rim, self.height, self.start = segment, rim, height, start

    def find(self, raw: np.ndarray, joints: np.ndarray, jaw: float) -> Outline | None:
        at = find_plate(self.segment(raw), joints, jaw, self.rim, self.height, self.start, known=False)
        return None if at is None else Outline(joints, jaw, at)

    def varied(self) -> bool:
        """With the hand always turned or tipped alike, the fit can't tell the camera's angle from the joints' zeros."""
        turned, tipped = (np.ptp([f(s.joints) for s in self.shots]) for f in (lambda q: q[4], lambda q: q[1:4].sum()))
        for enough, how in ((turned > TURNED, "with the wrist turned, a quarter turn one way or the other"),
                            (tipped > TIPPED, "with the hand tipped forward or back")):
            if not enough:
                self.say(f"One more, {how}.") if self.asked != how else None
                self.asked = how
                return False
        return True
