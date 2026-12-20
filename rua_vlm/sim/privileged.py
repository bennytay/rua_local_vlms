"""True LIBERO scene geometry for the pilot's scripted expert. The student never sees this.

Everything is in Neso's public frame: metres, origin at the robot's mounting base, world axes
(Neso's LIBERO adapter only translates, it does not rotate), so the expert's move_to targets are
valid tool arguments as they are.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float)


def _collision_geoms(model, body_id: int) -> list[int]:
    root = model.body_rootid[body_id]
    return [g for g in range(model.ngeom)
            if model.body_rootid[model.geom_bodyid[g]] == root and (model.geom_contype[g] or model.geom_conaffinity[g])]


def _aabb(sim, geoms: list[int], fallback: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    model, data = sim.model, sim.data
    raw = getattr(model, "_model", model)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in geoms:
        centre, half = raw.geom_aabb[g, :3], raw.geom_aabb[g, 3:]
        rot = np.asarray(data.geom_xmat[g]).reshape(3, 3)
        pts = data.geom_xpos[g] + (centre + _CORNERS * half) @ rot.T
        lo, hi = np.minimum(lo, pts.min(0)), np.maximum(hi, pts.max(0))
    if not np.isfinite(lo).all():
        return fallback.copy(), fallback.copy()
    return lo, hi


def libero_privileged_state(backend) -> dict[str, Any]:
    """Objects of interest, every object's box, the TCP and what the gripper holds."""
    inner = backend.env.env
    sim = inner.sim
    base = np.asarray(backend.get_robot_base_position(), dtype=float)
    objects: dict[str, dict] = {}
    for name, body_id in inner.obj_body_id.items():
        pos = np.asarray(sim.data.body_xpos[body_id], dtype=float)
        lo, hi = _aabb(sim, _collision_geoms(sim.model, body_id), pos)
        objects[name] = {"position": (pos - base).tolist(), "lo": (lo - base).tolist(), "hi": (hi - base).tolist()}
    interest = list(getattr(inner, "obj_of_interest", []) or [])
    robot = inner.robots[0]
    grip_site = robot.eef_site_id if hasattr(robot, "eef_site_id") else sim.model.site_name2id("gripper0_grip_site")
    tcp = np.asarray(sim.data.site_xpos[grip_site], dtype=float) - base
    held = None
    for name in objects:
        obj = inner.objects_dict.get(name)
        if obj is None:
            continue
        try:
            if inner._check_grasp(gripper=robot.gripper, object_geoms=obj):
                held = name
                break
        except Exception:  # noqa: BLE001 - grasp check is best-effort across LIBERO versions
            break
    finger_qpos = [sim.data.qpos[i] for i in getattr(robot, "_ref_gripper_joint_pos_indexes", [])]
    return {
        "target": interest[0] if interest else None,
        "goal": interest[1] if len(interest) > 1 else None,
        "objects": objects,
        "tcp": tcp.tolist(),
        "held": held,
        # Panda fingers: each joint ~0.04 m when open. None if the robot model doesn't say.
        "gripper_open": bool(sum(abs(q) for q in finger_qpos) > 0.03) if finger_qpos else None,
    }
