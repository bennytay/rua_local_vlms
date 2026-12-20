"""LIBERO through Neso's own environment layer, run in-process (no MCP server, no Codex).

Neso's MCP worker drives a generator, `neso.environments.worker.episode_session`, that owns the
LIBERO backend, the end-effector controller and the task outcome. We drive the same generator
directly and format results with Neso's own `_tool_result`, so the student sees byte-identical
tool text, the same PNG observations and the same success checks as Neso-27B did, at a fraction
of the overhead (Neso runs a Codex CLI, an adapter and an HTTP MCP server per episode).

Run this inside the LIBERO interpreter (see infra/setup_sim.sh); `neso` must be importable.
"""

from __future__ import annotations

import base64
import json
import os
import secrets
from typing import Any

from .session import SessionStatus, ToolResult


def _ensure_headless_gl() -> None:
    # Neso's worker sets these for LIBERO subprocesses; we run in-process, so set them here.
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])


FRESH_LAYOUT_OFFSET = 1_000_000


class NesoLiberoSession:
    """One LIBERO episode with Neso's tools: init, get_observation, move_to, move_by, set_gripper.

    `init_state` below FRESH_LAYOUT_OFFSET picks one of LIBERO's 50 official initial states (the
    evaluation protocol). At or above it, it seeds a fresh layout sampled from the task's BDDL
    regions, so training rollouts (pilot demos, Semi-OPD) never see an evaluation start.
    """

    def __init__(self, suite: str, task: str | int, init_state: int | list[float] = 0, *,
                 instruction: str | None = None, resolution: int = 256, max_actions: int = 200,
                 objective: str | None = None):
        _ensure_headless_gl()
        from neso.environments.backends import build_backend
        from neso.environments.worker import episode_session

        init_kwargs = {"suite": suite, "task": task, "resolution": resolution}
        task_config = {"environment": "libero", "init_kwargs": init_kwargs, "reset_kwargs": {},
                       "objective": objective, "task_snapshot": None, "max_actions": max_actions}
        self.backend = build_backend("libero", init_kwargs, task=task_config)
        if isinstance(init_state, int) and init_state >= FRESH_LAYOUT_OFFSET:
            reset_kwargs = {"init_state": self._fresh_layout(init_state), "gripper_target": 1.0}
        else:
            reset_kwargs = {"init_state": init_state}
        task_config["reset_kwargs"] = reset_kwargs
        self._session = episode_session({**task_config, "environment": "Libero",
                                         "lease_id": secrets.token_hex(8)}, env=self.backend)
        first = next(self._session)
        if "error" in first:
            raise RuntimeError(f"LIBERO backend failed to start: {first['error']}")
        self._info = first["result"]
        self._outcome: dict[str, Any] = {}
        self._initialized = False
        self._closed = False
        self._turn = 0
        self.reset_kwargs = reset_kwargs
        self.instruction = instruction or self.backend._task_catalog.get_task(self.backend.task_index).language
        self.meta = {"environment": "libero", "suite": suite, "task": self.backend.task,
                     "init_state": init_state if isinstance(init_state, int) else "explicit",
                     "max_actions": max_actions, "resolution": resolution}

    def _fresh_layout(self, seed: int) -> list[float]:
        """A new object layout from the BDDL placement regions, as a full simulator state."""
        native = self.backend.env
        native.seed(seed)
        native.reset()
        return native.get_sim_state().tolist()

    # -- generator plumbing -------------------------------------------------------------------
    def _op(self, operation: str, arguments: dict | None = None) -> Any:
        response = self._session.send((operation, arguments or {}, {"turn_id": self._turn or None}))
        if update := response.get("outcome"):
            self._outcome = update["state"]
        self._info = response.get("info", self._info)
        if "error" in response:
            raise _EnvironmentError(response["error"])
        return response["result"]

    def _mcp_info(self) -> dict:
        return {**self._info, "name": "Libero", "initialized": self._initialized}

    # -- tools --------------------------------------------------------------------------------
    def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        import jsonschema
        from neso.environments.mcp.metadata import public_environment_info
        from neso.environments.mcp.schemas import INITIALIZATION_REQUIRED, tool_definitions

        self._turn += 1
        try:
            if name != "init" and not self._initialized:
                raise RuntimeError(INITIALIZATION_REQUIRED)
            definitions = {t["name"]: t for t in tool_definitions(self._mcp_info(), for_validation=True)}
            if name not in definitions:
                raise ValueError(f"Unknown tool: {name}")
            json.dumps(args, allow_nan=False)
            jsonschema.validate(args, definitions[name]["inputSchema"])
            if name == "init":
                if self._initialized:
                    raise RuntimeError("Environment is already initialized. Call init({}) only once per episode.")
                self._op("reset", self.reset_kwargs)
                observation = self._op("get_observation")
                self._initialized = True
                result = {"environment_info": public_environment_info(self._mcp_info()), "observation": observation}
            elif name == "get_environment_info":
                result = public_environment_info(self._mcp_info())
            else:
                result = self._op(name, args)
            return _format(name, result)
        except Exception as exc:  # noqa: BLE001 - tool errors go back to the model, as over MCP
            message = exc.message if isinstance(exc, jsonschema.ValidationError) else str(exc)
            return ToolResult(text=message, is_error=True, task_success=self.status.success)

    @property
    def status(self) -> SessionStatus:
        o = self._outcome
        return SessionStatus(
            success=bool(o.get("task_success")),
            ever_succeeded=bool(o.get("ever_task_success")),
            num_actions=int(o.get("num_moves", 0)),
            max_actions=o.get("max_actions", self.meta["max_actions"]),
            failed=bool(o.get("task_failure")),
        )

    def outcome(self) -> dict:
        """Neso's outcome snapshot (progress metrics, peak progress, failure reason)."""
        return dict(self._outcome)

    def privileged_state(self) -> dict[str, Any]:
        from .privileged import libero_privileged_state

        return libero_privileged_state(self.backend)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._session.send(("close", {}, {}))
        except StopIteration:
            pass
        finally:
            self._session.close()

    def __enter__(self) -> NesoLiberoSession:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class _EnvironmentError(RuntimeError):
    pass


def _format(name: str, result: dict) -> ToolResult:
    """Neso's MCP formatting (`_tool_result`), unwrapped from MCP types."""
    from neso.environments.mcp.server import _tool_result

    call = _tool_result(name, result)
    text = "".join(c.text for c in call.content if getattr(c, "type", None) == "text")
    images = [base64.b64decode(c.data) for c in call.content if getattr(c, "type", None) == "image"]
    success = bool(result.get("task_success")) if isinstance(result, dict) else False
    return ToolResult(text=text, images=images, is_error=False, task_success=success)
