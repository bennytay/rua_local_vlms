"""Where the camera sits on the hand, how its lens bends the picture, and how high the table is.

A printed checkerboard with markers lies flat on the table while the switched-off arm is moved by hand and
held still over it a couple of dozen times. Two fits follow:

1. the lens, from the board alone (each picture's own view of it is free);
2. the camera's place on the hand, the board's place on the table and small corrections to the joints' zeros
   (LeRobot's are only as good as the hand that set them), from all the pictures at once.

The table's height is where the board turns out to lie. Pictures kept out of the second fit show how far
off positions on the table will be.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import model
from .camera import SIZE, Eye, Lens

SQUARES = (8, 5)
SQUARE_MM = 33.0  # 264 x 165 mm: an A4 sheet on its side
MARKER_SHARE = 0.74
MIN_CORNERS = 8
MIN_SHOTS = 15
GOOD_MM = 5.0  # simulated runs kept their success up to a camera off by about 2 degrees and 5 mm


def board(square: float) -> cv2.aruco.CharucoBoard:
    """`square`: a square's side in metres, as measured on the print."""
    return cv2.aruco.CharucoBoard(SQUARES, square, square * MARKER_SHARE,
                                  cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))


def print_board(path: str | Path) -> None:
    """An A4 PDF to print at 100 %."""
    from PIL import Image

    dpi = 300
    size = [round(n * SQUARE_MM / 25.4 * dpi) for n in SQUARES]
    page = np.full((round(210 / 25.4 * dpi), round(297 / 25.4 * dpi)), 255, np.uint8)
    top, left = (page.shape[0] - size[1]) // 2, (page.shape[1] - size[0]) // 2
    page[top:top + size[1], left:left + size[0]] = board(SQUARE_MM / 1000).generateImage(tuple(size))
    cv2.putText(page, f"Print at 100 %. A square should measure {SQUARE_MM:.0f} mm.", (left, page.shape[0] - 60),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(page).save(path, resolution=dpi)


@dataclass(frozen=True)
class Shot:
    joints: np.ndarray  # five, as the servos say
    pixels: np.ndarray  # (N, 2) raw picture
    corners: np.ndarray  # (N, 3) on the board (m)


def find_board(raw: np.ndarray, square: float) -> tuple[np.ndarray, np.ndarray] | None:
    """(pixels, corners on the board), or None when too little of it is seen."""
    grey = cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY)
    b = board(square)
    at, ids, _, _ = cv2.aruco.CharucoDetector(b).detectBoard(grey)
    if ids is None or len(ids) < MIN_CORNERS:
        return None
    corners = b.getChessboardCorners()[ids.ravel()].astype(float)
    if np.linalg.svd(corners - corners.mean(axis=0), compute_uv=False)[1] < 1.4 * square:
        return None  # nearly all on one line
    return at.reshape(-1, 2).astype(float), corners


@dataclass(frozen=True)
class Calibration:
    eye: Eye
    zero: np.ndarray  # rad, added to the servos' five joint angles
    table_z: float
    off_mm: float  # median and 95th percentile error of a board corner's place, on pictures not fitted
    off_mm_95: float
    look: list[float] = field(default_factory=list)  # the joints to look from; found on first use
    shown: float = 0.0

    @property
    def good(self) -> bool:
        return self.off_mm <= GOOD_MM

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            "lens_k": self.eye.lens.k.tolist(), "lens_d": self.eye.lens.d.tolist(), "size": list(self.eye.lens.size),
            "camera_in_hand": self.eye.in_hand.tolist(), "joint_zero_deg": np.degrees(self.zero).tolist(),
            "table_z": self.table_z, "off_mm": self.off_mm, "off_mm_95": self.off_mm_95, "look": list(self.look),
            "shown": self.shown}, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> Calibration:
        if not Path(path).exists():
            raise FileNotFoundError(f"no camera calibration at {path}: run `rua so101 calibrate` first")
        d = json.loads(Path(path).read_text())
        lens = Lens(np.array(d["lens_k"]), np.array(d["lens_d"]), tuple(d["size"]))
        return cls(Eye(lens, np.array(d["camera_in_hand"])), np.radians(d["joint_zero_deg"]), d["table_z"],
                   d["off_mm"], d["off_mm_95"], d["look"], d["shown"])


# --- the fits ----------------------------------------------------------------------------------------

def _pose(v: np.ndarray) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = cv2.Rodrigues(np.asarray(v[:3], float))[0], v[3:6]
    return t


def _vector(t: np.ndarray) -> np.ndarray:
    return np.concatenate([cv2.Rodrigues(t[:3, :3])[0].ravel(), t[:3, 3]])


def _lens(v: np.ndarray, size) -> Lens:
    """From focal lengths, middle and the first two bends; more bends than that only fit noise."""
    return Lens(np.array([[v[0], 0, v[2]], [0, v[1], v[3]], [0, 0, 1.0]]), np.array([v[4], v[5], 0.0, 0.0]), size)


def fit_lens(shots: list[Shot], size: tuple[int, int] = SIZE, rounds: int = 40) -> tuple[Lens, list[np.ndarray], float]:
    """The lens, the board's pose before the camera in every shot, and the typical error in pixels.

    Levenberg-Marquardt on the lens and every board pose at once, from the maker's lens. (OpenCV's own
    fisheye calibration makes its first guess of a pose from the bent picture and can end up far off.)
    """
    nominal = Lens.nominal(size)
    lens = np.array([nominal.k[0, 0], nominal.k[1, 1], nominal.k[0, 2], nominal.k[1, 2], *nominal.d[:2]])
    nudge = np.array([1e-2, 1e-2, 1e-2, 1e-2, 1e-5, 1e-5])
    poses = []
    for s in shots:
        rays = nominal.rays(s.pixels)
        flat = (rays[:, :2] / rays[:, 2:]).reshape(-1, 1, 2)
        ok, turn, place = cv2.solvePnP(s.corners.reshape(-1, 1, 3), flat, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            raise ValueError("a picture of the board makes no sense: start again")
        poses.append(np.concatenate([turn.ravel(), place.ravel()]))

    def off(lens, pose, s):
        t = _pose(pose)
        out = (_lens(lens, size).pixels(s.corners @ t[:3, :3].T + t[:3, 3]) - s.pixels).ravel()
        return np.nan_to_num(out, nan=500.0)

    def total(lens, poses):
        return sum(float(np.minimum(np.abs(r), r * r).sum()) for r in (off(lens, p, s) for p, s in zip(poses, shots)))

    damping, cost = 1e-3, total(lens, poses)
    for _ in range(rounds):
        parts = []
        for pose, s in zip(poses, shots):
            r = off(lens, pose, s)
            weight = np.sqrt(1 / np.maximum(1.0, np.abs(r)))
            to_lens = np.stack([(off(lens + d, pose, s) - r) / d.sum() for d in np.diag(nudge)], axis=1) * weight[:, None]
            to_pose = np.stack([(off(lens, pose + d, s) - r) / 1e-6 for d in np.eye(6) * 1e-6], axis=1) * weight[:, None]
            parts.append((to_lens, to_pose, r * weight))
        while damping < 1e8:
            # each pose only touches its own picture, so it is solved for in terms of the lens and taken out
            a, b, kept = np.zeros((6, 6)), np.zeros(6), []
            for to_lens, to_pose, r in parts:
                own = to_pose.T @ to_pose
                own += damping * np.diag(np.diag(own))
                cross = to_lens.T @ to_pose
                back = np.linalg.solve(own, np.column_stack([cross.T, to_pose.T @ r]))
                a += to_lens.T @ to_lens - cross @ back[:, :6]
                b += to_lens.T @ r - cross @ back[:, 6]
                kept.append(back)
            step = -np.linalg.solve(a + damping * np.diag(np.diag(a)), b)
            new_lens = lens + step
            new_poses = [p - back[:, 6] - back[:, :6] @ step for p, back in zip(poses, kept)]
            new_cost = total(new_lens, new_poses)
            if new_cost < cost:
                break
            damping *= 5
        else:
            break
        gain = 1 - new_cost / cost
        lens, poses, cost, damping = new_lens, new_poses, new_cost, max(damping / 5, 1e-9)
        if gain < 1e-6:
            break
    errors = np.concatenate([np.linalg.norm(off(lens, p, s).reshape(-1, 2), axis=1) for p, s in zip(poses, shots)])
    return _lens(lens, size), [_pose(p) for p in poses], float(np.sqrt(np.mean(errors**2)))


def _least_squares(residuals, x: np.ndarray, rounds: int = 60, sure: int = 0) -> np.ndarray:
    """Levenberg-Marquardt with numerical slopes; large residuals weigh less (Huber), but not the last `sure` ones."""
    def weighted(x):
        r = residuals(x)
        share = np.minimum(1.0, 2.0 / np.maximum(np.abs(r), 1e-12))
        share[len(r) - sure:] = 1.0
        return r * np.sqrt(share)

    r, damping = weighted(x), 1e-3
    for _ in range(rounds):
        slopes = np.stack([(weighted(x + d) - r) / 1e-6 for d in np.eye(len(x)) * 1e-6], axis=1)
        normal, down = slopes.T @ slopes, -slopes.T @ r
        while damping < 1e8:
            step = np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-9), down)
            new = weighted(x + step)
            if new @ new < r @ r:
                break
            damping *= 5
        else:
            return x
        gain = 1 - (new @ new) / (r @ r)
        x, r, damping = x + step, new, max(damping / 5, 1e-9)
        if gain < 1e-9:
            break
    return x


# x: camera in hand (6), board on table (6), zeros of shoulder lift, elbow and wrist flex (3). The pan's zero
# can't be told from the board's place, nor the roll's from the camera's, and neither matters for the same reason.
def _zero(x: np.ndarray) -> np.ndarray:
    return np.array([0.0, *x[12:15], 0.0])


def _residuals(shots: list[Shot], lens: Lens):
    rays = [lens.rays(s.pixels) for s in shots]

    def residuals(x):
        in_hand, on_table, zero = _pose(x[:6]), _pose(x[6:12]), _zero(x)
        out = []
        for shot, seen in zip(shots, rays):
            camera = model.hand(shot.joints + zero) @ in_hand
            local = (shot.corners @ on_table[:3, :3].T + on_table[:3, 3] - camera[:3, 3]) @ camera[:3, :3]
            local /= np.linalg.norm(local, axis=1, keepdims=True)
            # the joints' slack moves whole pictures by about a third of a degree, so corners of one count together
            out.append(((local - seen) / (math.radians(0.35) * math.sqrt(len(seen)))).ravel())
        up = on_table[:3, 2]  # the board lies flat on the table the arm stands on, whichever way up its axes are
        out.append(np.append(up[:2] / math.radians(0.7), zero[1:4] / math.radians(3.0)))
        return np.concatenate(out)

    return residuals


def _fit_place(shots: list[Shot], lens: Lens, seen: list[np.ndarray]) -> np.ndarray:
    hands = [model.hand(s.joints) for s in shots]
    turn, place = cv2.calibrateHandEye([h[:3, :3] for h in hands], [h[:3, 3] for h in hands],
                                       [t[:3, :3] for t in seen], [t[:3, 3] for t in seen], method=cv2.CALIB_HAND_EYE_PARK)
    in_hand = np.eye(4)
    in_hand[:3, :3], in_hand[:3, 3] = turn, place.ravel()
    boards = np.array([h @ in_hand @ t for h, t in zip(hands, seen)])
    on_table = boards[np.argmin(np.linalg.norm(boards[:, :3, 3] - np.median(boards[:, :3, 3], axis=0), axis=1))]
    return _least_squares(_residuals(shots, lens), np.concatenate([_vector(in_hand), _vector(on_table), np.zeros(3)]))


def _misses(shots: list[Shot], lens: Lens, x: np.ndarray) -> np.ndarray:
    """How far (m) from their fitted place on the table the board's corners appear to be."""
    in_hand, on_table, zero = _pose(x[:6]), _pose(x[6:12]), _zero(x)
    out = []
    for s in shots:
        camera = model.hand(s.joints + zero) @ in_hand
        rays = lens.rays(s.pixels) @ camera[:3, :3].T
        true = s.corners @ on_table[:3, :3].T + on_table[:3, 3]
        hit = camera[:3, 3] + rays * ((true[:, 2] - camera[2, 3]) / rays[:, 2])[:, None]
        out.append(np.linalg.norm(hit - true, axis=1))
    return np.concatenate(out)


def calibrate(shots: list[Shot], size: tuple[int, int] = SIZE) -> Calibration:
    if len(shots) < MIN_SHOTS:
        raise ValueError(f"{len(shots)} pictures of the board: at least {MIN_SHOTS} are needed")
    lens, seen, error = fit_lens(shots, size)
    if error > 2.0:
        raise ValueError(f"the lens doesn't fit ({error:.1f} px off): was the board flat and the arm held still?")
    kept, tested = [i for i in range(len(shots)) if i % 4 != 3], [i for i in range(len(shots)) if i % 4 == 3]
    trial = _fit_place([shots[i] for i in kept], lens, [seen[i] for i in kept])
    misses = 1000 * _misses([shots[i] for i in tested], lens, trial)
    x = _fit_place(shots, lens, seen)
    on_table = _pose(x[6:12])
    middle = on_table @ np.append(np.mean([s.corners.mean(axis=0) for s in shots], axis=0), 1.0)
    return Calibration(Eye(lens, _pose(x[:6])), _zero(x), float(middle[2]), float(np.median(misses)),
                       float(np.percentile(misses, 95)))


class Collector:
    """Takes a shot whenever the arm is held still somewhere new with the board in view."""

    STILL, STILL_S = math.radians(0.25), 0.6
    NEW = math.radians(7)
    thing = "sheet"

    def __init__(self, servos, camera, square: float, say=print):
        self.servos, self.camera, self.square, self.say = servos, camera, square, say
        self.shots: list[Shot] = []
        self._since, self._last, self._told = None, None, ""

    def varied(self) -> bool:
        """Whether the pictures differ enough; the sheet's many corners tell enough from any."""
        return True

    def poll(self) -> bool:
        """Call in a loop; True when a shot was taken."""
        q, now = self.servos.read().joints, self.servos.now()
        q, jaw = q[:5], q[5]
        if self._last is None or np.abs(q - self._last).max() > self.STILL:
            self._last, self._since = q, now
            return False
        if now - self._since < self.STILL_S:
            return False
        if any(np.abs(q - s.joints).max() < self.NEW for s in self.shots):
            self._tell("got this one: move on")
            return False
        raw = self.camera.read()
        after = self.servos.read().joints[:5]
        if np.abs(after - q).max() > self.STILL:
            return False
        shot = self.find(raw, (q + after) / 2, float(jaw))
        if shot is None:
            self._tell(f"the camera doesn't see enough of the {self.thing} from here")
            return False
        self.shots.append(shot)
        self._told = ""
        self.say(f"picture {len(self.shots)}")
        return True

    def find(self, raw: np.ndarray, joints: np.ndarray, jaw: float) -> Shot | None:
        found = find_board(raw, self.square)
        return found and Shot(joints, *found)

    def _tell(self, text: str) -> None:
        if text != self._told:
            self._told = text
            self.say(text)
