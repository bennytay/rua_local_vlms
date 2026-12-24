"""Where the hand goes to look at the table, and the picture it takes there."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import model
from .camera import Eye, View, covered, looking


@dataclass(frozen=True)
class Area:
    """The part of the table worked on (m, base frame): what the look must show."""

    x: tuple[float, float] = (0.12, 0.34)
    y: tuple[float, float] = (-0.17, 0.17)
    z: float = 0.0

    @property
    def middle(self) -> np.ndarray:
        return np.array([sum(self.x) / 2, sum(self.y) / 2, self.z])

    def points(self, n: int = 9) -> np.ndarray:
        xs, ys = np.meshgrid(np.linspace(*self.x, n), np.linspace(*self.y, n))
        return np.column_stack([xs.ravel(), ys.ravel(), np.full(n * n, self.z)])


def picture(eye: Eye, raw: np.ndarray, hand: np.ndarray, area: Area, stretch: np.ndarray | float = 1.0) -> View:
    """The area as seen from across the table: the robot's side at the top, its left on the right."""
    origin = eye.pose(hand)[:3, 3]
    rotation = looking((area.middle - origin) * stretch, np.zeros(3), np.array([-1.0, 0.0, 0.0]))
    local = (area.points(5) - origin) * stretch @ rotation
    widest = float(np.abs(local[:, :2] / local[:, 2:]).max())
    return eye.view(raw, hand, rotation, 2 * math.atan(min(widest * 1.08, math.tan(math.radians(60)))), stretch=stretch)


def shows(eye: Eye, q: np.ndarray, area: Area, jaw: float = 0.0) -> float:
    """The share of the area the camera sees from joints `q`, the hand not in the way."""
    hand = model.hand(q)
    blank = np.zeros((eye.lens.size[1], eye.lens.size[0], 3), np.uint8)
    view = picture(eye, blank, hand, area)
    clear = view.seen & ~covered(view, hand, model.hand_parts(jaw))
    at = np.rint(view.pixels(area.points()))
    inside = np.isfinite(at).all(axis=1) & (at >= 0).all(axis=1) & (at < view.seen.shape[0]).all(axis=1)
    at = at[inside].astype(int)
    return float(clear[at[:, 1], at[:, 0]].sum()) / len(inside)


def rims_seen(view: View, rims: list[np.ndarray]) -> float:
    """The share of these points (N, 3) that is within the camera's picture; the hand may hide them."""
    at = np.rint(view.pixels(np.concatenate(rims)))
    inside = np.isfinite(at).all(axis=1) & (at >= 0).all(axis=1) & (at < view.seen.shape[0]).all(axis=1)
    at = at[inside].astype(int)
    return float(view.seen[at[:, 1], at[:, 0]].sum()) / len(inside)


def _rough(eye: Eye, q: np.ndarray, points: np.ndarray) -> float:
    """`shows` without drawing: rays to the points, and the hand as the cone between them and the fingers."""
    pose = eye.pose(model.hand(q))
    at = eye.lens.pixels((points - pose[:3, 3]) @ pose[:3, :3])
    w, h = eye.lens.size
    with np.errstate(invalid="ignore"):
        return float(((at[:, 0] > 0) & (at[:, 0] < w) & (at[:, 1] > 0) & (at[:, 1] < h)).mean())


def best_look(eye: Eye, area: Area) -> tuple[np.ndarray, float]:
    """The joints the area is best seen from, and the share seen."""
    points, found = area.points(), []
    for lift in np.radians(np.arange(-95, 41, 9)):
        for elbow in np.radians(np.arange(-90, 91, 10)):
            for wrist in np.radians(np.arange(-90, 93, 10)):
                for roll in (math.pi / 2, -math.pi / 2):
                    q = np.array([0.0, lift, elbow, wrist, roll])
                    if not model.within_limits(q, 0.0):
                        continue
                    hand = model.hand(q)
                    camera = eye.pose(hand)[:3, 3]
                    if model.tool(q, 0.0)[2, 3] < area.z + 0.09 or camera[2] < area.z + 0.2:
                        continue
                    to = area.middle - camera
                    steep = -to[2] / np.linalg.norm(to)
                    if steep < math.sin(math.radians(50)):  # rims seen from the side can't be placed well
                        continue
                    if model.clearance(q, eye.in_hand[:3, 3]) < 0.005:
                        continue
                    found.append((_rough(eye, q, points) + 0.1 * steep, q))
    if not found:
        raise ValueError("the camera sees the table from nowhere the arm can hold it: is it calibrated?")
    found.sort(key=lambda f: -f[0])
    # drawing the hand takes longer, so only for a spread of the best
    best = max(found[:: max(1, len(found) // 400)][:60] + found[:40], key=lambda f: shows(eye, f[1], area) + 0.02 * f[0])
    return best[1], shows(eye, best[1], area)
