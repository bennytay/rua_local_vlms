"""The gripper camera: a wide lens on the hand, turned into the straight pictures the robot tools expect.

The camera is an InnoMaker U20CAM-1080P (the one the official SO-101 wrist mounts are made for): 1920x1080,
130 degrees corner to corner and 103 across by its maker's figures. A lens that wide bends straight lines,
so its pictures are never used as they are. `Eye.view` draws the picture a plain camera at the same place
would take, looking any way we like: turning a camera about its own centre loses nothing.
"""

from __future__ import annotations

import json
import math
import os
import shlex
import subprocess
import time
from dataclasses import dataclass

import cv2
import numpy as np

SIZE = (1920, 1080)
MAX_ANGLE = math.radians(66)  # off the lens's axis; past the picture's corners the lens model means nothing
CV_TO_GL = np.diag([1.0, -1.0, -1.0, 1.0])  # the harness's cameras look along -z with y up


class CameraError(RuntimeError):
    pass


@dataclass(frozen=True)
class Lens:
    """OpenCV's fisheye model. The default fits the maker's two angles; calibration measures the real one."""

    k: np.ndarray
    d: np.ndarray
    size: tuple[int, int] = SIZE

    @classmethod
    def nominal(cls, size: tuple[int, int] = SIZE) -> Lens:
        s = size[0] / 1920
        return cls(np.array([[1232 * s, 0, (size[0] - 1) / 2], [0, 1232 * s, (size[1] - 1) / 2], [0, 0, 1.0]]),
                   np.array([-0.165, 0.0, 0.0, 0.0]), size)

    def pixels(self, rays: np.ndarray) -> np.ndarray:
        """Where rays (N, 3: x right, y down, z ahead) land in the raw picture; NaN outside the lens's view."""
        rays = np.asarray(rays, float)
        flat = np.hypot(rays[:, 0], rays[:, 1])
        angle = np.arctan2(flat, rays[:, 2])
        t2 = angle**2
        bent = angle * (1 + t2 * (self.d[0] + t2 * (self.d[1] + t2 * (self.d[2] + t2 * self.d[3]))))
        scale = bent / np.maximum(flat, 1e-12)
        out = np.stack([self.k[0, 0] * rays[:, 0] * scale + self.k[0, 2],
                        self.k[1, 1] * rays[:, 1] * scale + self.k[1, 2]], axis=1)
        out[angle > MAX_ANGLE] = np.nan
        return out

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """Unit rays through raw pixels."""
        flat = cv2.fisheye.undistortPoints(np.asarray(pixels, float).reshape(-1, 1, 2), self.k, self.d).reshape(-1, 2)
        rays = np.column_stack([flat, np.ones(len(flat))])
        return rays / np.linalg.norm(rays, axis=1, keepdims=True)


@dataclass(frozen=True)
class View:
    """A plain picture: `pose` is camera to base with x right, y down, z ahead. `stretch`: it was taken of a world
    drawn out by these factors along the base's axes, from the same place."""

    image: np.ndarray
    seen: np.ndarray  # bool: the lens saw this pixel
    k: np.ndarray
    pose: np.ndarray
    stretch: np.ndarray | float = 1.0

    def pixels(self, points: np.ndarray) -> np.ndarray:
        local = (np.asarray(points, float) - self.pose[:3, 3]) * self.stretch @ self.pose[:3, :3]
        with np.errstate(divide="ignore", invalid="ignore"):
            flat = local[:, :2] / local[:, 2:]
        flat[local[:, 2] < 0.005] = np.nan
        return flat * [self.k[0, 0], self.k[1, 1]] + self.k[:2, 2]


def looking(at: np.ndarray, origin: np.ndarray, up: np.ndarray) -> np.ndarray:
    """The rotation (x right, y down, z ahead) of a camera at `origin` looking at a point, `up` upward."""
    z = at - origin
    z = z / np.linalg.norm(z)
    x = np.cross(-np.asarray(up, float), z)
    x = x / np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], axis=1)


@dataclass(frozen=True)
class Eye:
    """The camera on the hand: its lens, and its place in the hand's frame."""

    lens: Lens
    in_hand: np.ndarray  # camera to hand, x right, y down, z ahead

    @classmethod
    def nominal(cls, size: tuple[int, int] = SIZE, other_side: bool = False) -> Eye:
        """The official hex-nut mount: beside the hand, tipped 25 degrees toward the fingertips. `other_side`: the
        same turned half round the fingers' axis, so that the moving jaw is on the left of the picture."""
        t = np.eye(4)
        t[:3, :3] = [[1, 0, 0], [0, -0.9058, -0.4238], [0, 0.4238, -0.9058]]
        t[:3, 3] = (0.0025, 0.0734, 0.0066)
        if other_side:
            t = np.diag([-1.0, -1.0, 1.0, 1.0]) @ t
        return cls(Lens.nominal(size), t)

    def pose(self, hand: np.ndarray) -> np.ndarray:
        return hand @ self.in_hand

    def view(self, raw: np.ndarray, hand: np.ndarray, rotation: np.ndarray, fov: float, size: int = 512,
             stretch: np.ndarray | float = 1.0) -> View:
        """The picture a plain square camera at this place would take, turned `rotation`, `fov` (rad) across.
        Of a world drawn out by `stretch`, a plain camera's picture is one of the real world too: each pixel's ray only
        points elsewhere."""
        pose = self.pose(hand)
        focal = 0.5 * size / math.tan(fov / 2)
        k = np.array([[focal, 0, (size - 1) / 2], [0, focal, (size - 1) / 2], [0, 0, 1.0]])
        ys, xs = np.mgrid[:size, :size]
        rays = np.stack([(xs.ravel() - k[0, 2]) / focal, (ys.ravel() - k[1, 2]) / focal, np.ones(size * size)], axis=1)
        at = self.lens.pixels(rays @ rotation.T / stretch @ pose[:3, :3])
        w, h = self.lens.size
        with np.errstate(invalid="ignore"):
            seen = (at[:, 0] >= 0) & (at[:, 0] <= w - 1) & (at[:, 1] >= 0) & (at[:, 1] <= h - 1)
        at = np.where(seen[:, None], at, -10).astype(np.float32).reshape(size, size, 2)
        # shrink first where the raw picture is much finer than the plain one, or thin edges flicker
        ratio = self.lens.k[0, 0] / focal
        source = cv2.GaussianBlur(raw, (0, 0), 0.4 * ratio) if ratio > 1.5 else raw
        image = cv2.remap(source, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderValue=(0, 0, 0))
        out = np.eye(4)
        out[:3, :3], out[:3, 3] = rotation, pose[:3, 3]
        return View(image, seen.reshape(size, size), k, out, stretch)


def covered(view: View, hand: np.ndarray, parts: list[np.ndarray], grow: int = 9) -> np.ndarray:
    """The pixels of a view where the hand itself is (its parts' corners in the hand's frame), grown a little."""
    out = np.zeros(view.seen.shape, np.uint8)
    for part in parts:
        at = view.pixels(part @ hand[:3, :3].T + hand[:3, 3])
        at = at[np.isfinite(at).all(axis=1)].clip(-5000, 5000)
        if len(at) >= 3:
            cv2.fillConvexPoly(out, cv2.convexHull(at.astype(np.float32)).astype(np.int32), 1)
    return cv2.dilate(out, np.ones((grow, grow), np.uint8)) > 0


def camera_number(name: str) -> int:
    """OpenCV knows a Mac's cameras by their place in the order of their ids, which macOS lists with their names."""
    listed = subprocess.run(["system_profiler", "SPCameraDataType", "-json"], capture_output=True, text=True, timeout=30)
    cameras = sorted(json.loads(listed.stdout or "{}").get("SPCameraDataType", []), key=lambda c: c.get("spcamera_unique-id", ""))
    found = [k for k, c in enumerate(cameras) if c.get("_name") == name]
    if len(found) != 1:
        raise CameraError(f"{len(found)} cameras are called {name!r}; there are: {', '.join(c.get('_name', '?') for c in cameras) or 'none'}")
    return found[0]


class UsbCamera:
    """The real one. `read` gives a picture taken after the call, not one waiting in the driver."""

    def __init__(self, index: int | str, size: tuple[int, int] = SIZE, setup: str = ""):
        self.capture = cv2.VideoCapture(camera_number(index) if isinstance(index, str) and not index.isdigit() else int(index))
        if not self.capture.isOpened():
            raise CameraError(f"camera {index} does not open. On a Mac, allow the camera for your terminal app in "
                              "System Settings > Privacy & Security > Camera; `rua so101 cameras` lists what is there")
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.size = size
        self._frame()
        if setup:
            done = subprocess.run([os.path.expanduser(w) for w in shlex.split(setup)], capture_output=True, text=True, timeout=30)
            if done.returncode:
                raise CameraError(f"so101.camera_setup failed: {(done.stderr or done.stdout).strip()[-300:]}")
        deadline = time.monotonic() + (6.0 if setup else 3.0)  # exposure and white balance settle
        while time.monotonic() < deadline:
            self._frame()

    def _frame(self) -> np.ndarray:
        ok, frame = self.capture.read()
        if not ok:
            raise CameraError("the camera stopped sending pictures: check its cable")
        if (frame.shape[1], frame.shape[0]) != tuple(self.size):
            raise CameraError(f"the camera sends {frame.shape[1]}x{frame.shape[0]}, not {self.size[0]}x{self.size[1]}: "
                              "is it the right one? `rua so101 cameras` lists them, and so101.camera_size sets the size")
        return frame

    def read(self) -> np.ndarray:
        asked = time.monotonic()
        frame = self._frame()
        while time.monotonic() - asked < 0.25:  # what was already waiting comes back at once
            frame = self._frame()
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        self.capture.release()
