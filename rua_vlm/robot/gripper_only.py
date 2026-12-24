"""The harness's two-camera robot, played with one camera on the gripper and no depth.

The model was trained on two cameras, `agentview` (fixed, across the table) and `wrist`, both with depth.
This stands in for what is missing, without the model or its prompt changing:

* **agentview** is a picture the gripper camera took from a look pose above the table, turned half round so
  that the robot's side is at the top and its left is on the right, as in the fixed camera's picture. It is
  kept until something may have moved; then the hand goes back up and takes another. While the hand holds
  something the kept picture is used: the plate hasn't moved, and the hand would block the view.
* **depth** is drawn from a small map: a flat table at a known height, and on it the objects whose shape we
  were told (measured once with a ruler). Each is placed by fitting its known rim to its outline.

It overrides `views()`, where the harness gets every picture, so `find`, `look`, `measure`, `to_world` and
the rest work as they are. What it can't place (an object whose shape it wasn't told, or one that doesn't
stand on the table) measures as if it were flat on the table.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from . import harness  # noqa: F401  (puts rua_harness on the path)

from rua_harness.benches.libero.host import LiberoHost  # isort: skip
from rua_harness.benches.pose import rotation_of  # isort: skip
from rua_harness.vision.cameras import Camera  # isort: skip
from rua_harness.vision.rgbd import CANDIDATE_MIN_SCORE, TEXT_MIN_SCORE, DepthView  # isort: skip

from .session import StudySession  # isort: skip

MIN_SCORE = 0.15  # low, because an outline must also have the object's size
MIN_PIXELS = 60
MAX_MISFIT_M = 0.007  # an outline whose edge lies farther than this from the known rim is something else
RAY_STEP_M = 0.001
LIFT_M = 0.10  # straight up before going to look


@dataclass(frozen=True)
class Shape:
    """A round object, open at the top (a bowl, a plate): what SAM 3 should look for, and its size in metres."""

    words: str
    rim_radius: float
    base_radius: float
    height: float  # table to rim
    floor: float = 0.004  # table to the inside bottom


LIBERO_TABLE_Z = -0.013
LIBERO_SHAPES = (Shape("bowl", rim_radius=0.056, base_radius=0.026, height=0.053),
                 Shape("plate", rim_radius=0.069, base_radius=0.045, height=0.017))
SPARE_STEPS = 2000  # simulator steps for going to look, on top of the task's own budget


@dataclass(frozen=True)
class Placed:
    shape: Shape
    x: float
    y: float


def fit_rim(mask: np.ndarray, camera: Camera, shape: Shape, table_z: float, ignore: np.ndarray,
            steep: bool = False) -> tuple[Placed, float] | None:
    """Where the object stands, and how badly (m) its rim fits the outline.

    Seen from above, a bowl's outline is its rim: a circle of known radius at a known height. Edge pixels at
    the picture's border or against the robot are not the rim and are left out, so a part of it is enough.
    `steep`: the wall may stick out under the rim, as a bowl's with straight sides does when seen from beside it.
    """
    inside = np.pad(mask, 1)
    inner = inside[:-2, 1:-1] & inside[2:, 1:-1] & inside[1:-1, :-2] & inside[1:-1, 2:]
    edge = mask & ~inner
    edge[[0, -1]] = False
    edge[:, [0, -1]] = False
    # an outline that ends where the picture does can end some pixels early or late (`steep`: only the real camera's does)
    by = 7 if steep else 2
    near_robot = np.pad(ignore, by)
    near_robot = np.any([np.roll(near_robot, (dy, dx), (0, 1)) for dy in (-by, 0, by) for dx in (-by, 0, by)], axis=0)[by:-by, by:-by]
    ys, xs = np.nonzero(edge & ~near_robot)
    if len(xs) < MIN_PIXELS // 2:
        return None
    rim = camera.on_plane(np.stack([xs, ys], axis=1), table_z + shape.height)[:, :2]
    rim = rim[np.isfinite(rim).all(axis=1)]
    if len(rim) < MIN_PIXELS // 2:
        return None
    centre = (rim.min(axis=0) + rim.max(axis=0)) / 2
    for _ in range(30):  # Gauss-Newton on the distance to a circle, far edge pixels weighing less
        away = rim - centre
        distance = np.linalg.norm(away, axis=1).clip(1e-6)
        off = distance - shape.rim_radius
        weight = 1 / np.maximum(1.0, np.abs(off) / 0.003)
        direction = away / distance[:, None]
        step = np.linalg.lstsq(direction * weight[:, None], off * weight, rcond=None)[0]
        centre = centre + step
        if np.linalg.norm(step) < 1e-5:
            break
    if steep:
        return _fit_rim_and_foot(rim, centre, camera, shape, table_z)
    misfit = float(np.median(np.abs(np.linalg.norm(rim - centre, axis=1) - shape.rim_radius)))
    return Placed(shape, float(centre[0]), float(centre[1])), misfit


def _fit_rim_and_foot(edge: np.ndarray, centre: np.ndarray, camera: Camera, shape: Shape, table_z: float) -> tuple[Placed, float]:
    """`fit_rim` to the outline of rim and foot together, at the rim's height: the hull of two circles, the foot's
    being smaller there and nearer the camera."""
    high = camera.position[2] - table_z
    share = (high - shape.height) / high
    at = np.linspace(0, 1, 15)[:, None]

    def off(c):
        foot = camera.position[:2] + share * (c - camera.position[:2])
        middles = c + at * (foot - c)
        radii = shape.rim_radius + at[:, 0] * (share * shape.base_radius - shape.rim_radius)
        return (np.linalg.norm(edge[:, None] - middles, axis=2) - radii).min(axis=1)

    for _ in range(30):
        r = off(centre)
        weight = 1 / np.maximum(1.0, np.abs(r) / 0.003)
        slopes = np.stack([(off(centre + d) - r) / 1e-5 for d in np.eye(2) * 1e-5], axis=1)
        step = np.linalg.lstsq(slopes * weight[:, None], -r * weight, rcond=None)[0]
        centre = centre + step
        if np.linalg.norm(step) < 1e-5:
            break
    return Placed(shape, float(centre[0]), float(centre[1])), float(np.median(np.abs(off(centre))))


def map_depth(camera: Camera, table_z: float, objects: list[Placed]) -> np.ndarray:
    """The depth picture (m along the optical axis) of a flat table with the known objects on it."""
    h, w = camera.height, camera.width
    ys, xs = np.mgrid[:h, :w]
    rays = camera.rays(np.stack([xs.ravel(), ys.ravel()], axis=1))
    origin = camera.position
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (table_z - origin[2]) / rays[:, 2]
    t = np.where((rays[:, 2] < -1e-6) & (t > 0), t, np.nan)
    for item in objects:
        shape, centre = item.shape, np.array([item.x, item.y])
        top = table_z + shape.height
        if origin[2] <= top:
            continue
        # only rays that pass over the object's round footprint between its rim's height and the table
        enter, leave = (origin[:2] + rays[:, :2] * ((z - origin[2]) / rays[:, 2])[:, None] for z in (top, table_z))
        along = leave - enter
        s = np.clip(((centre - enter) * along).sum(1) / np.maximum((along**2).sum(1), 1e-12), 0, 1)
        near = np.isfinite(t) & (np.linalg.norm(enter + along * s[:, None] - centre, axis=1) <= shape.rim_radius)
        hit = np.flatnonzero(near)
        if not len(hit):
            continue
        heights = np.append(np.arange(shape.height, 0, -RAY_STEP_M), 0.0)
        tz = (table_z + heights[None, :] - origin[2]) / rays[hit, 2][:, None]
        r = np.linalg.norm(origin[:2] + rays[hit, None, :2] * tz[..., None] - centre, axis=2)
        slope = np.clip((r - shape.base_radius) / max(shape.rim_radius - shape.base_radius, 1e-6), 0, 1)
        wall = np.where(r <= shape.rim_radius, shape.floor + (shape.height - shape.floor) * slope, 0.0)
        first = np.argmax(heights[None, :] <= wall, axis=1)
        t[hit] = np.fmin(t[hit], tz[np.arange(len(hit)), first])
    forward = rays @ camera.axis
    return np.nan_to_num(t * forward, nan=0.0).reshape(h, w).astype(np.float32)


def turned(camera: Camera, name: str) -> Camera:
    """The camera whose picture is this one's turned half round."""
    pose = camera.pose.copy()
    pose[:3, :2] *= -1
    k = camera.k
    if k is not None:
        k = k.copy()
        k[0, 2], k[1, 2] = camera.width - 1 - k[0, 2], camera.height - 1 - k[1, 2]
    return replace(camera, name=name, pose=pose, k=k)


class GripperOnlyHost(LiberoHost):
    """`look_from`: the grasp point's position at the look pose, the hand pointing straight down."""

    shapes: tuple[Shape, ...] = LIBERO_SHAPES
    look_from: tuple[float, float, float] = (0.55, 0.0, 0.42)
    table_z: float = LIBERO_TABLE_Z
    steep = False  # see fit_rim

    def __init__(self, session, opened, **kwargs):
        self.kept: DepthView | None = None  # the picture that stands in for agentview
        self.objects: list[Placed] = []
        self.moved = True  # something may have moved since `kept` was taken
        self.looks = 0
        super().__init__(session, opened, **kwargs)
        if self.scene is not None:
            self._sam, self.scene.segment = self.scene.segment, self._segment

    def _segment(self, view: DepthView, **prompt) -> list:
        """SAM 3's outlines. From straight above it is unsure of things that it knows well from the side: a "black
        bowl" can score too low to be shown, and a model told that there is nothing there guesses. So an outline
        of a known object's size is shown even at a low score, next to the best such one, and where the full
        name gives none, the plain one ("bowl") is asked for."""
        found = self._sam(view, **prompt)
        words = (prompt.get("text") or "").lower().split()
        for shape in self.shapes:
            if shape.words not in words:
                continue
            fits = self._known([s for s in found if s.score >= CANDIDATE_MIN_SCORE], view, shape)[0]
            if not fits and len(words) > 1:
                fits = self._known(self._sam(view, text=shape.words, min_score=MIN_SCORE), view, shape)[0]
            if fits:
                best = max(s.score for s in fits)
                shown = [replace(s, score=max(s.score, TEXT_MIN_SCORE)) for s in fits if s.score >= best / 2]
                return shown + [s for s in found if not any(s is f for f in fits)]
        return found

    def _known(self, found: list, view: DepthView, shape: Shape) -> tuple[list, list[Placed]]:
        """The outlines that fit the shape's rim, and where those objects stand."""
        fits = [(s, fit_rim(s.mask, view.camera, shape, self.table_z, view.robot, self.steep)) for s in found if s.area >= MIN_PIXELS]
        fits = [(s, fit[0]) for s, fit in fits if fit is not None and fit[1] <= MAX_MISFIT_M]
        return [s for s, _ in fits], [placed for _, placed in fits]

    def _gripper(self, opening):
        out = super()._gripper(opening)
        self.moved = True
        return out

    def _grip_asked(self, opening, start):
        if self.holding:
            self.moved = True
        super()._grip_asked(opening, start)

    def views(self, cams=None) -> dict[str, DepthView]:
        if self.kept is None or (self.moved and not self.holding):
            self._look_again()
        step = self.session.step
        if self._views is None or self._views[0] != step:
            wrist = self._shoot()
            wrist.depth = map_depth(wrist.camera, self.table_z, self.objects)
            self._views = (step, {"agentview": replace(self.kept, step=wrist.step), "wrist": wrist})
        return self._views[1]

    def _shoot(self) -> DepthView:
        obs = self._call("observe", cams=["wrist"], robot_mask=True)["obs"]
        c = obs["cameras"]["wrist"]
        camera = Camera("wrist", float(c["focal"]), np.asarray(c["pose"], float), int(c["width"]), int(c["height"]),
                        k=c.get("k"))
        image = obs["images"]["wrist"]
        return DepthView("wrist", image, np.zeros(image.shape[:2], np.float32), camera,
                         np.asarray(obs["robot"]["wrist"], bool), step=int(obs["step"]))

    def _look_again(self) -> None:
        """Up to the look pose, a picture, the objects placed, and back to where the hand was."""
        before = self._tcp().copy()
        up = before.copy()
        up[2, 3] = max(before[2, 3], min(before[2, 3] + LIFT_M, self.look_from[2]))
        over = np.eye(4)
        over[:3, :3] = rotation_of(90.0, 0.0, 0.0)
        over[:3, 3] = self.look_from
        with self.session.unseen():
            for pose in (up, over):
                self._call("goto", pose=pose, grip=None, dry_run=False, speed=None)
            view = self._shoot()
            self.objects = self._place(view)
            for pose in (up, before):
                self._call("goto", pose=pose, grip=None, dry_run=False, speed=None)
        camera = turned(view.camera, "agentview")
        self.kept = DepthView("agentview", np.ascontiguousarray(view.image[::-1, ::-1]),
                              map_depth(camera, self.table_z, self.objects), camera,
                              np.ascontiguousarray(view.robot[::-1, ::-1]), step=view.step)
        self.moved = False
        self.looks += 1
        self._views = None
        self.log({"kind": "look_again", "objects": [(o.shape.words, round(o.x, 4), round(o.y, 4)) for o in self.objects]})

    def _place(self, view: DepthView) -> list[Placed]:
        if self.scene is None:
            return []
        out = []
        for shape in self.shapes:
            found = self._segment(view, text=shape.words, min_score=MIN_SCORE)
            out += self._known([s for s in found if s.score >= TEXT_MIN_SCORE], view, shape)[1]
        return out


class GripperOnlySession(StudySession):
    """Going to look costs time, not steps: the model is told of, and held to, the task's usual budget."""

    host_class = GripperOnlyHost

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.look_steps = 0

    def open_args(self) -> dict[str, Any]:
        return {**super().open_args(), "spare_steps": SPARE_STEPS}

    @contextmanager
    def unseen(self) -> Iterator[None]:
        before = super().step or 0
        try:
            yield
        finally:
            self.look_steps += (super().step or 0) - before

    @property
    def step(self) -> int | None:
        step = super().step
        return None if step is None else step - self.look_steps

    @property
    def step_limit(self) -> int | None:
        limit = super().step_limit
        return None if limit is None else limit - SPARE_STEPS

    @property
    def over(self) -> bool:
        return super().over or (self.step is not None and self.step >= self.step_limit)

    def over_reason(self) -> str:
        if self.step is not None and self.step >= self.step_limit and not self.status.get("success"):
            return f"the step budget is used up ({self.step} of {self.step_limit})"
        return super().over_reason()

    @property
    def verdict(self) -> dict | None:
        verdict = super().verdict
        return verdict and {**verdict, "step": self.step, "step_limit": self.step_limit}
