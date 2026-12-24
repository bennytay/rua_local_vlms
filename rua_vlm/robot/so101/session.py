"""The model plays the real arm: Fast-RUA's harness with `So101Server` where its simulator was.

Prompt, tools and pictures are those of training (gripper_only.py stands in for the fixed camera and the
depth). Nothing on a real table reports success, so the arm looks: after something was carried and let
go, a bowl standing where the plate is ends the attempt as solved. So does a bowl that was let go over the plate
when nothing like a dish is then seen elsewhere: in a plate of its own colour it can't be told from it.
"""

from __future__ import annotations

import logging
import math
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .. import harness  # noqa: F401  (puts rua_harness on the path)

from rua_harness.benches import armhost  # isort: skip
from rua_harness.benches.armhost import opening_of  # isort: skip
from rua_harness.benches.libero.session import LiberoSession  # isort: skip
from rua_harness.kernel import host as kernel  # isort: skip
from rua_harness.runtime import card  # isort: skip
from rua_harness.vision.cameras import Camera  # isort: skip
from rua_harness.vision.rgbd import DepthView  # isort: skip

from ...config import PlayConfig, So101Config  # isort: skip
from ..gripper_only import LIBERO_SHAPES, LIBERO_TABLE_Z, MAX_MISFIT_M, MIN_PIXELS, MIN_SCORE, GripperOnlyHost, Placed, Shape, fit_rim, map_depth  # isort: skip
from . import arm as arm_module  # isort: skip
from .server import So101Server  # isort: skip

log = logging.getLogger(__name__)

ON_PLATE_M = 0.03  # between the middles of bowl and plate
NEAR_M, FAR_M = 0.17, 0.31  # where the arm works well
SURE = 0.4  # SAM 3's score for something that is a dish, standing or not
AROUND_M = 0.02  # a hand this far outside a thing's rim still means it
ELSEWHERE_M = 0.03  # an outline this far from where the thing stands is of something else
UNLIKE = 1.15  # two sizes differing by this factor are told apart by their outlines
SAME_OUTLINE = 0.8  # shared part of two outlines that are of one thing
FILLS = 0.35  # an outline has at least this share of the dish it is taken for: a bowl may stand in a plate
NAMED_M = 0.003  # SAM 3 being sure of the name makes up for this much misfit
FLAT = LIBERO_SHAPES[1].height
WALL_M = 0.006
GIVE_UP_AFTER = 8  # failed scripts in a row: the 2B then repeats itself until its turns are used up


def shapes(cfg: So101Config) -> tuple[Shape, Shape]:
    # a wall needs some width to show in the depth picture
    return (Shape("bowl", cfg.bowl_rim, min(cfg.bowl_base, cfg.bowl_rim - WALL_M), cfg.bowl_height),
            Shape("plate", cfg.plate_rim, min(cfg.plate_base, cfg.plate_rim - WALL_M), cfg.plate_height))


def scale(cfg: So101Config) -> tuple[float, float]:
    """The 2B tends to grasp 4 cm from a bowl's middle, whatever the bowl measures: right for the one it was
    trained with, inside a wider one. So with a wide bowl everything it is told is shrunk until the bowl has that
    size, or a little less so that the open jaws' outer one clears the rim by more, and what it says is stretched
    again. Upward it is told of a bowl as high as the one it knows. Returns the factors along the table and up."""
    known = LIBERO_SHAPES[0].rim_radius
    if cfg.bowl_rim <= 1.15 * known:
        return 1.0, 1.0
    return 0.9 * known / cfg.bowl_rim, LIBERO_SHAPES[0].height / cfg.bowl_height


def full_name(shape: Shape, instruction: str) -> str:
    """What the instruction calls it: "black bowl". By the bare word SAM 3 hardly knows a bowl from above."""
    found = re.search(rf"\b(?:the|a|an)\s+((?:[\w-]+\s+){{0,3}}?{shape.words})\b", instruction.lower())
    return found[1] if found else shape.words


def same(a: np.ndarray, b: np.ndarray) -> bool:
    return bool((a & b).sum() > SAME_OUTLINE * (a | b).sum())


def off(point, thing: Placed) -> float:
    """How far (m) from the thing's middle, along the table."""
    x, y = (point.x, point.y) if isinstance(point, Placed) else point[:2]
    return math.hypot(x - thing.x, y - thing.y)


class So101Host(GripperOnlyHost):
    """From the height this arm can look from, a bowl's outline fits a plate's rim and the other way round (the
    bowl is smaller but nearer), so the size alone doesn't tell which is which, as it does in LIBERO."""

    steep = True
    table_z = LIBERO_TABLE_Z  # where the server puts the table for the model

    def __init__(self, session, opened, **kwargs):
        self.shapes = session.shapes
        self.plate: Placed | None = None  # where it was last seen: the bowl will hide it
        self.carried = False
        self.held: tuple[np.ndarray, tuple] | None = None  # the hand from the middle of the bowl's foot, its angles
        self.dishes: list[np.ndarray] = []  # where the last look saw anything like a bowl or plate, of whatever size
        self.named: list[tuple[np.ndarray, Placed]] = []  # the outlines the last look placed them by
        self.watched: list = []  # the dishes' rims when the look was last aimed
        self.put: np.ndarray | None = None  # where a bowl was last let go
        super().__init__(session, opened, **kwargs)

    def _slipped(self, moved: bool = True) -> list[str]:
        self.carried |= bool(self.holding and moved)
        return super()._slipped(moved)

    def _gripper(self, opening):
        at = self._tcp()[:3, 3]
        if self.holding and self.held and opening_of(opening) > 0.05:
            self.put = at[:2] - self.held[0][:2]
        out = super()._gripper(opening)
        self.held = None
        if out.holding:
            self.put, at = None, self._tcp()[:3, 3]
            near = [o for o in self.objects if o.shape.words == "bowl" and off(at, o) < o.shape.rim_radius + AROUND_M]
            if near:
                bowl = min(near, key=lambda o: off(at, o))
                self.held = at - [bowl.x, bowl.y, self.table_z], self.asked
        return out

    def _fit(self, outline, view: DepthView, shape: Shape) -> tuple[Placed, float]:
        """Where it stands if it is this, and how badly (m) that fits. A handle's few edge pixels lie on any circle, so
        an outline must also fill a good part of what such a dish there would."""
        fit = fit_rim(outline.mask, view.camera, shape, self.table_z, view.robot, self.steep) if outline.area >= MIN_PIXELS else None
        if fit is None or fit[1] > MAX_MISFIT_M:
            return Placed(shape, 0.0, 0.0), math.inf
        turn = np.linspace(0, 2 * math.pi, 48, endpoint=False)
        rings = [np.column_stack([fit[0].x + r * np.cos(turn), fit[0].y + r * np.sin(turn), np.full(48, self.table_z + z)])
                 for r, z in ((shape.rim_radius, shape.height), (shape.base_radius, 0.0))]
        hull = cv2.convexHull(np.concatenate([view.camera.project(r)[0] for r in rings]).astype(np.float32))
        whole = np.zeros(outline.mask.shape, np.uint8)
        cv2.fillConvexPoly(whole, np.rint(hull).astype(np.int32), 1)
        whole = whole.astype(bool) & ~view.robot
        # at the picture's edge most of it may be hidden: with less than a third to see, a piece isn't taken for the thing
        enough = FILLS * max(whole.sum(), cv2.contourArea(hull) / 3)
        return fit[0], fit[1] if (whole & outline.mask).sum() > enough else math.inf

    def _known(self, found: list, view: DepthView, shape: Shape) -> tuple[list, list[Placed]]:
        """Those of this shape. One that the last look placed keeps its name; else, where the two shapes look different
        in size from here, without those that the other fits better: a big plate's outline can pass for a bowl's."""
        def looks(shape) -> float:
            high = view.camera.position[2] - self.table_z
            return shape.rim_radius * high / max(high - shape.height, 0.01)

        others = [o for o in self.shapes if max(looks(o), looks(shape)) > UNLIKE * min(looks(o), looks(shape))]
        kept = []
        for outline in found:
            placed, misfit = self._fit(outline, view, shape)
            name = next((p.shape.words for m, p in self.named if view.cam == "agentview" and same(m, outline.mask)), None)
            if misfit < math.inf and (name == shape.words if name else all(misfit <= self._fit(outline, view, o)[1] for o in others)):
                kept.append((outline, placed))
        return [o for o, _ in kept], [p for _, p in kept]

    def _place(self, view: DepthView) -> list[Placed]:
        """The dishes in the picture. Two that look alike are named together: cut off by the picture's edge, or with its
        handle in the outline, a bowl can fit a plate's rim as well as its own, but then the plate doesn't fit a bowl's."""
        if self.scene is None:
            return []
        self.named, self.dishes = [], []
        outlines, scores = [], []  # each thing once, with its score by either shape's name
        for shape in self.shapes:
            name = full_name(shape, self.session.instructed)
            for words in dict.fromkeys((name, shape.words)):
                for o in self._sam(view, text=words, min_score=MIN_SCORE):
                    at = next((i for i, other in enumerate(outlines) if same(o.mask, other.mask)), len(outlines))
                    if at == len(outlines):
                        outlines.append(o)
                        scores.append(dict.fromkeys((s.words for s in self.shapes), 0.0))
                    # found by its full name counts for more than by the bare word
                    scores[at][shape.words] = max(scores[at][shape.words], o.score if words == name else o.score / 2)
        costs = []  # (cost, outline, where it stands)
        for i, o in enumerate(outlines):
            if o.score >= SURE:
                middle = np.argwhere(o.mask).mean(axis=0)[::-1]
                self.dishes.append(view.camera.on_plane(middle[None], self.table_z)[0, :2])
            for shape in self.shapes:
                placed, misfit = self._fit(o, view, shape)
                if misfit < math.inf:
                    costs.append((misfit - NAMED_M * scores[i][shape.words], i, placed))
        costs.sort(key=lambda c: c[0])
        bowls, plates = ([c for c in costs if c[2].shape is shape] for shape in self.shapes)
        pairs = [(a, b) for a in bowls for b in plates if a[1] != b[1]]
        kept = list(min(pairs, key=lambda p: p[0][0] + p[1][0])) if pairs else costs[:1]
        for c in costs:  # and whatever else there is, by what it fits best
            if all(c[1] != k[1] and off(c[2], k[2]) > ELSEWHERE_M for k in kept):
                kept.append(c)
        self.named = [(outlines[i].mask, placed) for _, i, placed in kept]
        return [placed for _, placed in self.named]

    def _segment(self, view: DepthView, **prompt) -> list:
        """Without outlines of the other thing, above all not of the bowl in the hand when the plate behind it is
        asked for: the bowl was once put 3 cm off the plate's middle for that."""
        found = super()._segment(view, **prompt)
        words = (prompt.get("text") or "").lower().split()
        for shape in self.shapes:
            if shape.words not in words or not any(o.shape.words == shape.words for o in self.objects) or (self.holding and shape.words == "bowl"):
                continue

            def right(outline, shape=shape) -> bool:
                off = self._off(outline, view, shape)
                others = [self._off(outline, view, other) for other in self.shapes if other is not shape]
                if off is None:  # part of it, or no such thing at all, or the other thing: two orange dishes look alike
                    return not (self.holding and view.cam == "wrist") and not any(o is not None and o < ELSEWHERE_M for o in others)
                return off < min([ELSEWHERE_M, *(o for o in others if o is not None)])

            found = [o for o in found if right(o)]
        return found

    def _off(self, outline, view: DepthView, shape: Shape) -> float | None:
        """Taken for this shape, how far (m) the outline is from where such a thing stands. None if it doesn't fit."""
        placed = self._known([outline], view, shape)[1]
        return min((math.hypot(placed[0].x - o.x, placed[0].y - o.y) for o in self.objects if o.shape.words == shape.words),
                   default=math.inf) if placed else None

    def _see_table(self) -> DepthView:
        """A picture from above, and the dishes placed by it. The arm stays up there until "back"."""
        obs = self._call("look")["obs"]
        c = obs["cameras"]["agentview"]
        camera = Camera("agentview", float(c["focal"]), np.asarray(c["pose"], float), int(c["width"]), int(c["height"]),
                        k=c["k"])
        image = obs["images"]["agentview"]
        view = DepthView("agentview", image, np.zeros(image.shape[:2], np.float32), camera, obs["robot"]["agentview"],
                         step=int(obs["step"]))
        self.objects = self._place(view)
        return view

    def _look_again(self) -> None:
        view = self._see_table()
        rims = [(o.x, o.y, self.table_z + o.shape.height, o.shape.rim_radius) for o in self.objects]
        new = len(rims) != len(self.watched) or any(math.dist(a[:2], b[:2]) > ELSEWHERE_M for a, b in zip(rims, self.watched))
        if new and self._call("watch", dishes=rims)["moved"]:
            view = self._see_table()
            self.log({"kind": "look_aimed", "at": rims})
        self.watched = rims if new else self.watched
        if self.carried and self.plate and not any(o.shape.words == "plate" for o in self.objects) and any(
                math.hypot(o.x - self.plate.x, o.y - self.plate.y) < o.shape.rim_radius + self.plate.shape.rim_radius
                for o in self.objects):
            # under the bowl, off its middle: too little of its rim shows, and it would measure as a stain on the table
            self.objects.append(self.plate)
        # a plate flatter than LIBERO's would measure as a stain on the table, with a warning: draw it as high as that one
        self.objects = [replace(o, shape=replace(o.shape, height=max(o.shape.height, FLAT))) for o in self.objects]
        view.depth = map_depth(view.camera, self.table_z, self.objects)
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
        if done or self._maybe_on_plate():
            self._call("done", sure=done)  # it doesn't go near the bowl again
        else:
            self._call("back")

    def _maybe_on_plate(self) -> bool:
        """Let go over the plate's middle and still seen about there: whoever watches can tell if it stands in it.
        Going on would only disturb it: a good real take measured 3.4 cm off and the model took hold of the bowl again."""
        plates = [o for o in self.objects if o.shape.words == "plate"] or [self.plate]
        return self.put is not None and any(
            p and off(self.put, p) < self.session.on_plate and any(o.shape.words == "bowl" and off(o, p) < 1.5 * self.session.on_plate for o in self.objects)
            for p in plates)

    def _bowl_on_plate(self) -> bool:
        if not self.carried or self.plate is None:
            return False
        # the plate may have been pushed away: where it is seen now counts, and only if it isn't, where it was
        plates = [o for o in self.objects if o.shape.words == "plate"] or [self.plate]
        bowls = [o for o in self.objects if o.shape.words == "bowl"]
        near = self.session.on_plate
        if not bowls:
            # of the plate's colour, it isn't told from the plate: then it counts that it was let go there, and that there
            # is something, and nothing anywhere else
            return self.put is not None and any(
                off(self.put, p) < near and self.dishes and all(off(d, p) < p.shape.rim_radius for d in self.dishes) for p in plates)
        return any(math.hypot(o.x - p.x, o.y - p.y) < near for p in plates for o in bowls)


class So101Session(LiberoSession):
    host_class = So101Host

    def __init__(self, server: So101Server, cfg: So101Config, instruction: str):
        super().__init__({"task_name": "libero_spatial_t0", "eval_seed": 0}, python=sys.executable, profile="libero")
        self._server, self.instructed, self.budget = server, instruction, cfg.step_limit
        if cfg.aim_help:
            from .aim import AimedHost

            self.host_class = AimedHost
        self.on_plate = ON_PLATE_M * server.scale[0]
        self.shapes = [replace(s, rim_radius=k * s.rim_radius, base_radius=k * s.base_radius, height=up * s.height, floor=up * s.floor)
                       for k, up in [server.scale[1:]] for s in shapes(cfg)]

    def start_server(self, log_path: Path) -> None:
        self.server = self._server

    def open_args(self) -> dict[str, Any]:
        return {"instruction": self.instructed, "horizon": self.budget}

    def place_words(self, item: Placed) -> str:
        """Where something stands, for whoever set the table."""
        x, y = (np.array([item.x, item.y]) - self._server.shift[:2]) / self._server.scale[:2]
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
    if "__getitem__" not in kernel.BOOT:
        # `bowl[1]` is the y of its centre, as goto(bowl) goes to its centre. The 2B writes that at times, and then
        # mends the error with a wrong number
        kernel.BOOT = kernel.BOOT.replace("from rua_harness.kernel.worker", (
            "from rua_harness.robot.results import Thing; Thing.__getitem__ = lambda self, i: self.center[i]; "
            "from rua_harness.kernel.worker"))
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
