"""The gripper camera standing in for the fixed one: the geometry, without a simulator."""

from dataclasses import make_dataclass
from types import SimpleNamespace

import numpy as np
import pytest

try:
    from rua_vlm.robot.gripper_only import (
        MAX_MISFIT_M,
        GripperOnlyHost,
        Placed,
        Shape,
        fit_rim,
        map_depth,
        turned,
    )
except ImportError as exc:
    pytest.skip(str(exc), allow_module_level=True)

from rua_harness.vision.cameras import Camera

Found = make_dataclass("Found", ["mask", "score", "area"])
BOWL = Shape("bowl", rim_radius=0.056, base_radius=0.026, height=0.053)


def camera(tilt_deg=0.0) -> Camera:
    """0.5 m above the table, looking down (tilted by `tilt_deg`)."""
    t = np.radians(tilt_deg)
    pose = np.eye(4)
    pose[:3, :3] = [[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]]
    pose[:3, 3] = (0.5, 0.0, 0.5)
    return Camera("wrist", 330.0, pose, 512, 512)


def rim_outline(cam: Camera, x: float, y: float) -> np.ndarray:
    ys, xs = np.mgrid[:512, :512]
    points = cam.on_plane(np.stack([xs.ravel(), ys.ravel()], 1), BOWL.height)
    return (np.hypot(points[:, 0] - x, points[:, 1] - y) <= BOWL.rim_radius).reshape(512, 512)


@pytest.mark.parametrize("x,y,tilt", [(0.5, 0.0, 0), (0.62, 0.21, 15), (0.5, 0.375, 0)])  # the last is cut off by the edge
def test_a_bowl_is_placed_from_one_outline(x, y, tilt):
    cam = camera(tilt)
    placed, misfit = fit_rim(rim_outline(cam, x, y), cam, BOWL, 0.0, np.zeros((512, 512), bool))
    assert np.hypot(placed.x - x, placed.y - y) < 0.003 and misfit < 0.002


def test_something_of_another_size_does_not_fit():
    cam = camera()
    _, misfit = fit_rim(rim_outline(cam, 0.5, 0.0), cam, Shape("plate", 0.09, 0.06, 0.017), 0.0, np.zeros((512, 512), bool))
    assert misfit > MAX_MISFIT_M


def test_the_drawn_depth_is_the_bowl_and_the_table():
    cam = camera()
    depth = map_depth(cam, 0.0, [Placed(BOWL, 0.5, 0.0)])
    assert depth[256, 256] == pytest.approx(0.5 - BOWL.floor, abs=0.002)  # its inside bottom
    assert depth[20, 20] == pytest.approx(0.5, abs=1e-3)  # the table, by its depth along the axis
    assert depth.min() == pytest.approx(0.5 - BOWL.height, abs=0.003)  # its rim


def test_a_turned_picture_still_measures_right():
    cam = camera(10)
    other = turned(cam, "agentview")
    x, y = cam.pixel((0.6, 0.1, 0.0))
    assert other.pixel((0.6, 0.1, 0.0)) == pytest.approx((511 - x, 511 - y))


def test_a_bowl_its_colour_hides_is_found_as_a_bowl():
    cam = camera()
    bowl, blob = rim_outline(cam, 0.5, 0.0), np.zeros((512, 512), bool)
    blob[30:60, 30:200] = True

    def sam(view, text, **_):
        score = {"black bowl": 0.05, "bowl": 0.8, "red cup": 0.15}[text]
        return [Found(m, score, int(m.sum())) for m in (bowl, blob)]

    host = SimpleNamespace(steep=False, _sam=sam, shapes=(BOWL,), table_z=0.0)
    host._known = lambda *args: GripperOnlyHost._known(host, *args)
    view = SimpleNamespace(steep=False, camera=cam, robot=np.zeros((512, 512), bool))
    found = GripperOnlyHost._segment(host, view, text="black bowl")
    assert found[0].mask is bowl and found[0].score == 0.8
    assert all(f.score < 0.1 for f in found[1:])  # the blob isn't a bowl's size
    assert len(GripperOnlyHost._segment(host, view, text="red cup")) == 2  # left as SAM 3 gave it
