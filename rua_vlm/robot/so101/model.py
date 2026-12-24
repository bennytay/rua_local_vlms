"""The SO-101's geometry: where the hand is for given joints, and joints for a wanted hand pose.

Link sizes are those of the official model (TheRobotStudio/SO-ARM100, `so101_new_calib.xml`): every joint's
zero is the middle of its range, which is also the zero LeRobot's calibration makes. Frame: origin at the
base, x forward, y left, z up. Angles in radians, joints in `JOINTS` order without the gripper.

The arm has five joints, so of a hand pose it can meet the position, the pitch and the turn about the
pointing direction, but not a sideways tilt. Pointing straight down, which is how it picks things up, it
can take any yaw.

Only one jaw moves. The *grasp point* is the middle of the gap between the jaws, so it depends on how far
they are open; the arm shifts the hand as the jaws close, so that both close on the grasp point as a
parallel gripper's do.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
LIMITS = np.radians([[-110, 110], [-100, 100], [-96.8, 96.8], [-95, 95], [-157.2, 162.8]])
LIMIT_MARGIN = math.radians(2.0)

# each joint's frame in the one before it: position, quaternion (w, x, y, z); it turns about its own z
_LINKS = (((0.0388353, 0.0, 0.0624), (0.0, 0.0, -1.0, 0.0)),
          ((-0.0303992, -0.0182778, -0.0542), (0.5, -0.5, -0.5, -0.5)),
          ((-0.11257, -0.028, 0.0), (0.7071068, 0.0, 0.0, 0.7071068)),
          ((-0.1349, 0.0052, 0.0), (0.7071068, 0.0, 0.0, -0.7071068)),
          ((0.0, -0.0611, 0.0181), (0.0172091, -0.0172091, 0.706897, 0.706897)))

# In the hand's own frame (the last joint's) the fingers point along -z and the moving jaw opens toward +x.
PAD_X = -0.0079  # the fixed jaw's inner face
GRASP_Z = -0.0981  # the grasp point's place along the fingers
TIP_BELOW = 0.008  # how far the fingertips reach beyond it
# the moving jaw: joint angle (deg) -> gap between the jaws (m), measured on the official meshes
_JAW_DEG = np.array([-10.0, -5, 0, 10, 20, 30, 45, 60])
_JAW_GAP = np.array([0.0019, 0.0089, 0.0158, 0.0285, 0.0412, 0.0549, 0.0774, 0.0926])
STROKE = 0.08  # the gap that counts as fully open, as on the Panda the models were trained with


def gap_of(jaw: float) -> float:
    return float(np.interp(math.degrees(jaw), _JAW_DEG, _JAW_GAP))


def jaw_of(gap: float) -> float:
    return math.radians(float(np.interp(gap, _JAW_GAP, _JAW_DEG)))


def _quat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _fixed(pos, quat) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = _quat(quat), pos
    return t


_FIXED = [_fixed(p, q) for p, q in _LINKS]


def frames(q) -> list[np.ndarray]:
    """The pose of every joint's frame; the last is the hand's."""
    out, t = [], np.eye(4)
    for fixed, angle in zip(_FIXED, q):
        c, s = math.cos(angle), math.sin(angle)
        t = t @ fixed
        t[:3, :2] = t[:3, :2] @ np.array([[c, -s], [s, c]])
        out.append(t.copy())
    return out


def hand(q) -> np.ndarray:
    return frames(q)[-1]


def tool_in_hand(gap: float) -> np.ndarray:
    """Tool axes at the grasp point: x along the fingers, y along the line they close on, z = x cross y."""
    t = np.eye(4)
    t[:3, :3] = np.array([[0, 1, 0], [0, 0, -1], [-1, 0, 0]], float)
    t[:3, 3] = (PAD_X + gap / 2, 0.0, GRASP_Z)
    return t


def tool(q, gap: float) -> np.ndarray:
    return hand(q) @ tool_in_hand(gap)


def same_way(rotation: np.ndarray, like: np.ndarray) -> np.ndarray:
    """The jaws are alike to whoever asks for a grasp: of a tool rotation and the same one with the jaws
    swapped, the one nearer `like`."""
    swapped = rotation * np.array([1.0, -1.0, -1.0])
    return swapped if np.trace(like.T @ swapped) > np.trace(like.T @ rotation) else rotation


def angle_between(a: np.ndarray, b: np.ndarray) -> float:
    return math.acos(max(-1.0, min(1.0, (float(np.trace(a.T @ b)) - 1) / 2)))


def narrow(low: np.ndarray, high: np.ndarray) -> None:
    """For an arm that turns less far than the model."""
    LIMITS[:, 0] = np.maximum(LIMITS[:, 0], low)
    LIMITS[:, 1] = np.minimum(LIMITS[:, 1], high)


def within_limits(q, margin: float = LIMIT_MARGIN) -> bool:
    return bool(np.all(q >= LIMITS[:, 0] + margin) and np.all(q <= LIMITS[:, 1] - margin))


# --- the arm must not touch itself -------------------------------------------------------------------

CAMERA_IN_HAND = np.array([0.0, 0.073, 0.0])  # the official 32x32 mounts; calibration gives the real place
# the hand as balls in its own frame: centre, radius (m); the camera and its bracket are added to them
_HAND_BALLS = (((0.005, 0.0, -0.025), 0.035), ((0.0, 0.0, -0.065), 0.028), ((0.0, 0.0, -0.095), 0.018))


def _to_segment(p, a, b) -> float:
    ab = b - a
    s = float(np.clip((p - a) @ ab / (ab @ ab), 0, 1))
    return float(np.linalg.norm(p - a - s * ab))


def clearance(q, camera_in_hand=CAMERA_IN_HAND) -> float:
    """The least gap (m) between the hand with its camera and the arm's own upper parts and base."""
    pan, lift, elbow, wrist, h = frames(q)
    beside = pan[:3, :3] @ np.array([0.0, 0.0183, 0.0])  # the links run beside the middle of the arm
    shoulder, elbow_at, wrist_at = (f[:3, 3] + beside for f in (lift, elbow, wrist))
    front = pan[:3, :3] @ np.array([-0.030, 0.0, 0.0])
    foot = np.array([0.03, 0.0, 0.02])
    camera = np.asarray(camera_in_hand, float)
    balls = [(camera, 0.022), (camera * [1, 0.6, 1] + [0, 0, -0.012], 0.022), *_HAND_BALLS]
    least = math.inf
    for k, (centre, radius) in enumerate(balls):
        p = h[:3, :3] @ np.asarray(centre) + h[:3, 3]
        bones = [(shoulder, elbow_at, 0.032), (foot, shoulder + front * 0.4, 0.045), (np.array([-0.05, 0, 0.02]), foot, 0.045)]
        if k == 0:  # the rest of the hand is next to the forearm by construction
            bones.append((elbow_at, wrist_at, 0.030))
        least = min(least, *(_to_segment(p, a, b) - radius - thick for a, b, thick in bones))
    return least


# corners (mm) of the parts the hand's camera can see of the hand: the palm and the fixed finger in the hand's
# frame, the moving jaw in its own; from the official meshes
_PALM = ((-35, -14, -8), (-35, 13, -7), (-35, 14, -37), (-34, -16, -37), (-33, 16, -8), (-32, 8, -52), (-31, -10, -52),
         (-16, 22, -35), (-15, -22, -35), (-13, -24, -7), (-12, 23, -6), (11, -28, -5), (22, 24, -7), (23, 19, -33),
         (26, -22, -7), (27, -14, -36), (27, 14, -36), (29, 19, -7), (30, -15, -7), (30, 14, -33))
_FINGER = ((-32, -8, -52), (-31, 9, -52), (-28, -11, -50), (-28, 10, -50), (-14, -11, -51), (-14, 10, -51), (-13, 5, -98),
           (-13, 0, -104), (-11, -7, -84), (-8, -6, -94), (-8, -4, -101), (-8, 0, -104), (-8, 3, -102))
_JAW = ((-12, -82, 18), (-12, -81, 21), (-12, -79, 15), (-12, -79, 22), (-10, -8, 43), (-10, 0, -4), (-9, 3, 43),
        (-8, -82, 19), (-6, 8, -3), (-4, -73, 24), (-4, 9, 40), (3, 10, -3), (4, -60, 24), (1, 10, 40), (8, -8, 43),
        (9, -6, -5), (10, 2, -5), (10, 2, 43))
_JAW_HINGE = _fixed((0.0202, 0.0188, -0.0234), (0.7071068, 0.7071068, 0.0, 0.0))


def hand_parts(jaw: float) -> list[np.ndarray]:
    """The corners of each part of the hand, in the hand's frame (m), with the moving jaw at `jaw`."""
    c, s = math.cos(jaw), math.sin(jaw)
    corners = np.array(_JAW) / 1000 @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T
    return [np.array(_PALM) / 1000, np.array(_FINGER) / 1000, corners @ _JAW_HINGE[:3, :3].T + _JAW_HINGE[:3, 3]]


# --- joints for a pose --------------------------------------------------------------------------------

@dataclass(frozen=True)
class Reach:
    q: np.ndarray | None
    lean: float = 0.0  # rad between the hand's direction as asked and as found
    why: str = ""

    @property
    def ok(self) -> bool:
        return self.q is not None


def _unit(v) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), 1e-12)


def solve(point, pitch: float, closing, gap: float, start: np.ndarray, *, tries: int = 25) -> np.ndarray | None:
    """Joints that put the grasp point at `point` with the hand `pitch` (rad) below level in the arm's plane
    and the jaws closing as nearly along `closing` as the hand's direction allows. Newton from `start`,
    which decides between the two ways round."""
    q = np.array(start, float)

    def off(q):
        t = tool(q, gap)
        across = _unit(np.cross(t[:3, 0], closing))
        return np.array([*(t[:3, 3] - point), 0.1 * (q[1] + q[2] + q[3] - pitch), 0.1 * float(t[:3, 1] @ across)])

    error = off(q)
    for _ in range(tries):
        if np.abs(error).max() < 1e-5:
            return q
        jacobian = np.stack([(off(q + d) - error) / 1e-6 for d in np.eye(5) * 1e-6], axis=1)
        step = np.linalg.lstsq(jacobian, -error, rcond=1e-4)[0]
        step *= min(1.0, 0.5 / max(float(np.abs(step).max()), 1e-9))
        for shrink in (1.0, 0.5, 0.25, 0.1):
            new = q + shrink * step
            new_error = off(new)
            if np.linalg.norm(new_error) < np.linalg.norm(error):
                break
        else:
            return None
        q, error = new, new_error
    return q if np.abs(error).max() < 1e-4 else None


def _guess(point, pitch: float, rotation: np.ndarray, gap: float, way: float) -> np.ndarray | None:
    """Starting joints from plane geometry: the shoulder, elbow and wrist as a two-link arm, elbow up."""
    pan = -math.atan2(point[1], point[0] - 0.0388353)
    r = math.hypot(point[0] - 0.0388353, point[1])
    out, down = 0.0611 - GRASP_Z, 0.0
    wrist = np.array([r - out * math.cos(pitch) - down, point[2] + out * math.sin(pitch)])
    shoulder = np.array([0.0303992, 0.1166])
    upper, fore = math.hypot(0.11257, 0.028), math.hypot(0.1349, 0.0052)
    d = wrist - shoulder
    reach = float(np.linalg.norm(d))
    if reach > upper + fore or reach < abs(upper - fore):
        return None
    up = math.atan2(d[1], d[0]) + math.acos(np.clip((upper**2 + reach**2 - fore**2) / (2 * upper * reach), -1, 1))
    elbow = shoulder + upper * np.array([math.cos(up), math.sin(up)])
    fore_up = math.atan2(*(wrist - elbow)[::-1])
    lift = math.pi / 2 - math.atan2(0.028, 0.11257) - up
    bend = -fore_up + math.atan2(0.0052, 0.1349) - lift
    q = np.array([pan, lift, bend, pitch - lift - bend, 0.0])
    # the roll that lines the jaws up, turned half round for the other way
    t = tool(q, gap)
    y = rotation[:, 1] - (rotation[:, 1] @ t[:3, 0]) * t[:3, 0]
    q[4] = math.atan2(float(np.cross(t[:3, 1], y) @ -t[:3, 0]), float(t[:3, 1] @ y)) * -1
    q[4] = (q[4] + (0.0 if way > 0 else math.pi) + math.pi) % (2 * math.pi) - math.pi
    return q


def inverse(pose: np.ndarray, gap: float, *, now: np.ndarray | None = None, max_lean: float = math.radians(40),
            camera_side: float = 1.0, camera_in_hand=CAMERA_IN_HAND) -> Reach:
    """Joints for a tool pose, leaning the hand away from the asked direction by as little as reaches it, at
    most `max_lean`. Of the two ways round, the one near `now`, or else with the camera on the robot's side."""
    pose = np.asarray(pose, float)
    point, rotation = pose[:3, 3], pose[:3, :3]
    heading = np.array([point[0] - 0.0388353, point[1]])
    heading = heading / max(float(np.linalg.norm(heading)), 1e-9)
    a = rotation[:, 0]
    wanted = math.atan2(-a[2], float(a[:2] @ heading))  # past 90 degrees it points back at the robot
    best_why, other = "the arm is not long enough", None
    leans = [0.0] + [s * math.radians(d) for d in range(4, int(math.degrees(max_lean)) + 1, 4) for s in (-1, 1)]
    for lean in leans:
        pitch = wanted + lean
        if not math.radians(-30) <= pitch <= math.radians(130):
            continue
        found = []
        for way in (1, -1):
            start = _guess(point, pitch, rotation, gap, way)
            q = None if start is None else solve(point, pitch, rotation[:, 1], gap, start)
            if q is None:
                continue
            q[4] = (q[4] + math.pi) % (2 * math.pi) - math.pi
            if not within_limits(q):
                best_why = "a joint would be past the end of its travel"
                continue
            if clearance(q, camera_in_hand) < 0:
                best_why = "the hand would touch the arm itself"
                continue
            got = tool(q, gap)[:3, :3]
            off = angle_between(same_way(got, rotation), rotation)
            if off > max_lean + 1e-6:
                best_why = "the arm has five joints and cannot tilt the hand sideways like that"
                continue
            # don't turn the hand half round for nothing; else, the camera nearer the robot than the grasp point
            turn = 0.0 if now is None else abs(q[4] - now[4])
            behind = -float(hand(q)[:2, 1] @ heading) * camera_side > 0.2
            found.append((turn > math.radians(100), not behind, turn, off, q))
        if found:
            best = min(([other] if other else []) + found, key=lambda f: f[:3])
            if not best[0] or lean == leans[-1]:
                return Reach(best[4], best[3])
            other = best  # leaning a little more may save turning the hand round
    return Reach(other[4], other[3]) if other else Reach(None, why=best_why)
