"""The pilot's scripted expert: a closed-loop pick-and-place controller on privileged state.

It answers "what should the arm do next from *this* state?", so it can demonstrate whole
episodes and also relabel any state the student reaches (DAgger). It acts through the same
tools as the student, with the same argument names, in Neso's base frame.

Its reasoning text is deliberately generic ("move above the bowl"): the student only sees images
and the gripper pose, so a demonstration that quoted true object coordinates would teach it to
invent numbers it cannot know.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..chat import Message, assistant_message
from .base import PolicyOutput

APPROACH_HEIGHT = 0.08  # metres above the grasp point before descending
RIM_INSET = 0.008  # grasp the bowl wall this far inside its outer edge
GRASP_DEPTH = 0.012  # below the rim
CLEARANCE = 0.08  # carry height above the tallest object
RELEASE_GAP = 0.01  # bowl bottom above the plate top when releasing
XY_TOL, Z_TOL = 0.01, 0.012


@dataclass
class Plan:
    name: str
    args: dict
    thought: str


def _vec(v) -> list[float]:
    return [round(float(x), 4) for x in v]


def next_action(state: dict) -> Plan | None:
    """One step of the controller; None when the task looks done."""
    objects = state["objects"]
    target, goal = objects[state["target"]], objects[state["goal"]]
    tcp = np.asarray(state["tcp"], dtype=float)
    lo, hi = np.asarray(target["lo"]), np.asarray(target["hi"])
    glo, ghi = np.asarray(goal["lo"]), np.asarray(goal["hi"])
    centre, gcentre = (lo + hi) / 2, (glo + ghi) / 2
    size = hi - lo
    others_top = max((np.asarray(o["hi"])[2] for name, o in objects.items() if name != state["target"]),
                     default=hi[2])
    carry_z = max(others_top, hi[2]) + CLEARANCE  # gripper height when moving empty

    # Grasp the wall on the side nearer the robot's centre line; LIBERO's fingers close along y.
    radius = (size[0] + size[1]) / 4 - RIM_INSET
    side = -1.0 if centre[1] > 0 else 1.0
    grasp = np.array([centre[0], centre[1] + side * radius, hi[2] - GRASP_DEPTH])

    if state.get("held") == state["target"]:
        offset = tcp[:2] - centre[:2]
        drop_xy = gcentre[:2] + offset
        below = tcp[2] - lo[2]  # gripper height above the held bowl's bottom
        carry_z = others_top + CLEARANCE + below  # the bowl's bottom clears everything else
        release_z = ghi[2] + RELEASE_GAP + below
        far = np.linalg.norm(tcp[:2] - drop_xy) > XY_TOL
        if far and tcp[2] < carry_z - Z_TOL:
            return Plan("move_to", {"eef_position": _vec([tcp[0], tcp[1], carry_z])},
                        "I'm holding the bowl. Lift it clear of everything before carrying it.")
        if far:
            return Plan("move_to", {"eef_position": _vec([drop_xy[0], drop_xy[1], carry_z])},
                        "Carry the bowl over the plate.")
        if tcp[2] > release_z + Z_TOL:
            return Plan("move_to", {"eef_position": _vec([drop_xy[0], drop_xy[1], release_z])},
                        "The bowl is above the plate. Lower it until it nearly touches.")
        return Plan("set_gripper", {"gripper": "open"}, "The bowl is just above the plate. Release it.")

    on_goal = (np.linalg.norm(centre[:2] - gcentre[:2]) < max(ghi[0] - glo[0], 0.02) / 2
               and lo[2] < ghi[2] + 0.03)
    if on_goal:
        if tcp[2] < hi[2] + APPROACH_HEIGHT - Z_TOL:
            return Plan("move_to", {"eef_position": _vec([tcp[0], tcp[1], hi[2] + APPROACH_HEIGHT])},
                        "The bowl is on the plate. Move the gripper away.")
        return None
    if state.get("gripper_open") is False:
        return Plan("set_gripper", {"gripper": "open"}, "The gripper is closed on nothing. Open it and try again.")
    pre = grasp + np.array([0.0, 0.0, APPROACH_HEIGHT])
    if np.linalg.norm(tcp[:2] - grasp[:2]) > XY_TOL:
        if tcp[2] < min(pre[2], carry_z) - Z_TOL:
            return Plan("move_to", {"eef_position": _vec([tcp[0], tcp[1], pre[2]])},
                        "Raise the gripper before moving sideways.")
        return Plan("move_to", {"eef_position": _vec(pre)}, "Move above the edge of the black bowl.")
    if tcp[2] > grasp[2] + Z_TOL:
        return Plan("move_to", {"eef_position": _vec(grasp)}, "Lower the open gripper onto the bowl's rim.")
    return Plan("set_gripper", {"gripper": "close"}, "The fingers are around the rim. Close the gripper.")


class ScriptedExpert:
    """Privileged policy; `act` needs the session (it reads the true scene, not the prompt).

    `noise` jitters each move target (Gaussian, metres) so demonstrations from the same initial
    state differ, and the student sees small corrections in its data.
    """

    name = "scripted_expert"

    def __init__(self, noise: float = 0.0, seed: int = 0):
        self.noise = noise
        self.rng = np.random.default_rng(seed)

    def act(self, prompt: list[Message], images: list[bytes], tools: list[dict], *, session=None) -> PolicyOutput:
        if session is None:
            raise ValueError("ScriptedExpert needs the session's privileged state")
        if not _initialized(prompt):
            return PolicyOutput(assistant_message("", "Start the episode.", [
                {"id": "call_0", "function": {"name": "init", "arguments": {}}}]), format="scripted")
        plan = next_action(session.privileged_state())
        if plan is None:
            return PolicyOutput(assistant_message("The bowl is on the plate.", "The task looks done."), format="scripted")
        args = dict(plan.args)
        if self.noise and "eef_position" in args:
            args["eef_position"] = _vec(np.asarray(args["eef_position"]) + self.rng.normal(0, self.noise, 3))
        call = {"id": "call_0", "function": {"name": plan.name, "arguments": args}}
        return PolicyOutput(assistant_message("", plan.thought, [call]), format="scripted")


def _initialized(prompt: list[Message]) -> bool:
    return any(c["function"]["name"] == "init" for m in prompt if m.get("role") == "assistant"
               for c in m.get("tool_calls", []))
