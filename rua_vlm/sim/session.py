"""The robot-session interface the agent loop talks to.

A session is one episode. `call(name, args)` runs a tool and returns what the model sees next
(text + images), exactly as Neso's MCP server formats it. Sessions also expose bookkeeping the
model never sees (success, action count) and, for the pilot's scripted expert only, privileged
simulator state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class ToolResult:
    text: str
    images: list[bytes] = field(default_factory=list)  # PNG bytes, in camera order (main, wrist)
    is_error: bool = False
    task_success: bool = False

    def content(self, first_image_index: int) -> list[dict]:
        """Message content parts; images are numbered from `first_image_index`."""
        parts: list[dict] = [{"type": "text", "text": self.text}]
        parts += [{"type": "image", "index": first_image_index + i} for i in range(len(self.images))]
        return parts


@dataclass
class SessionStatus:
    success: bool = False  # task success after the latest action (Neso: not latched)
    ever_succeeded: bool = False
    num_actions: int = 0
    max_actions: int | None = None
    failed: bool = False  # the task can no longer succeed (Neso's task_failure)

    @property
    def done(self) -> bool:
        limit_hit = self.max_actions is not None and self.num_actions >= self.max_actions
        return self.success or self.failed or limit_hit


@runtime_checkable
class RobotSession(Protocol):
    instruction: str
    meta: dict[str, Any]

    def call(self, name: str, args: dict[str, Any]) -> ToolResult: ...

    @property
    def status(self) -> SessionStatus: ...

    def close(self) -> None: ...


class PrivilegedSession(RobotSession, Protocol):
    """Sessions that can show a scripted expert the true scene (pilot only)."""

    def privileged_state(self) -> dict[str, Any]: ...
