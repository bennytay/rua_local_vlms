"""Robot tool schemas, in the OpenAI function format chat templates render.

The tools are Neso's single-arm LIBERO MCP tools (same names, same arguments), so Neso-18K
trajectories, the teacher and the student all act through one interface:

    init()                                   -> {environment_info, observation}
    get_observation()                        -> {state, images}
    move_to(eef_position?, eef_rotation_deg?) absolute end-effector pose, metres / degrees
    move_by(eef_position_delta?, eef_rotation_delta_deg?)
    set_gripper(gripper: "open" | "close")

`compact_tools()` is our own short wording of these schemas, which saves prompt tokens on the
laptop. `neso_tools()` asks the installed Neso package for its exact published schemas, which is
what the teacher saw in training, so teacher scoring always uses those.
"""

from __future__ import annotations

from typing import Any

ACTION_TOOLS = ("move_to", "move_by", "set_gripper")
TOOL_NAMES = ("init", "get_observation", *ACTION_TOOLS)

_VEC3 = {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3}


def _fn(name: str, description: str, properties: dict | None = None, required: list[str] | None = None) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties or {},
                "required": required or [],
                "additionalProperties": False,
            },
        },
    }


def compact_tools() -> list[dict]:
    frame = "Robot base frame: origin at the arm's mounting base, +x forward, +y left, +z up."
    return [
        _fn("init", "Start the episode. Call once, first. Returns environment info and the first observation."),
        _fn("get_observation", "Return the gripper state and the current camera images without moving."),
        _fn(
            "move_to",
            f"Move the gripper to an absolute pose and return the new observation. {frame} "
            "Omitted fields keep their current values; the gripper keeps its open/close target.",
            {
                "eef_position": {**_VEC3, "description": "Target [x, y, z] in metres."},
                "eef_rotation_deg": {**_VEC3, "description": "Target [rx, ry, rz], fixed-axis XYZ Euler degrees."},
            },
        ),
        _fn(
            "move_by",
            f"Move the gripper by a relative offset and return the new observation. {frame}",
            {
                "eef_position_delta": {**_VEC3, "description": "[dx, dy, dz] in metres."},
                "eef_rotation_delta_deg": {**_VEC3, "description": "[rx, ry, rz] in degrees."},
            },
        ),
        _fn(
            "set_gripper",
            "Open or close the gripper without moving the arm; returns the new observation.",
            {"gripper": {"type": "string", "enum": ["open", "close"]}},
            ["gripper"],
        ),
    ]


def neso_tools(environment_info: dict | None = None) -> list[dict]:
    """Neso's MCP tool definitions as OpenAI functions (needs `neso` installed).

    Without `environment_info` this uses a single-arm LIBERO description, which is what Neso's
    server publishes before init; pass the real info for the exact post-init text.
    """
    from neso.environments.mcp.schemas import tool_definitions

    info = environment_info or {"coordinate_system": {"arms": ["left"]}, "gripper_opening_unit": "normalized"}
    out = []
    for tool in tool_definitions(info):
        if tool["name"] not in TOOL_NAMES and tool["name"] != "get_environment_info":
            continue
        out.append({
            "type": "function",
            "function": {"name": tool["name"], "description": tool["description"], "parameters": tool["inputSchema"]},
        })
    return out


def get_tools(kind: str, environment_info: dict | None = None) -> list[dict]:
    if kind == "compact":
        return compact_tools()
    if kind == "neso":
        return neso_tools(environment_info)
    raise ValueError(f"Unknown tool schema kind {kind!r} (compact | neso)")


def validate_call(name: str, args: dict[str, Any]) -> str | None:
    """Cheap client-side check; returns an error message, or None if the call looks valid.

    The environment validates fully; this only catches what the student most often gets wrong,
    so a malformed call is reported to the model as an error instead of crashing the episode.
    """
    if name not in TOOL_NAMES:
        return f"Unknown tool {name!r}. Available: {', '.join(TOOL_NAMES)}."
    if name == "set_gripper":
        if args.get("gripper") not in ("open", "close"):
            return "set_gripper needs gripper='open' or 'close'."
        return None
    if name in ("move_to", "move_by"):
        keys = (("eef_position", "eef_rotation_deg") if name == "move_to"
                else ("eef_position_delta", "eef_rotation_delta_deg"))
        present = [k for k in keys if k in args]
        if not present:
            return f"{name} needs at least one of {', '.join(keys)}."
        extra = set(args) - set(keys)
        if extra:
            return f"{name} got unknown arguments: {', '.join(sorted(extra))}."
        for k in present:
            v = args[k]
            if not (isinstance(v, list) and len(v) == 3 and all(isinstance(x, (int, float)) for x in v)):
                return f"{k} must be a list of three numbers."
    return None
