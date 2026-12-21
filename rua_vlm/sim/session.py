"""The robot-session interface the agent loop talks to.

A session is one episode. `call(name, args)` runs a tool and returns what the model sees next
(text + images), exactly as Neso's MCP server formats it. Sessions also expose bookkeeping the
model never sees (success, action count).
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

    def content(self, first_image_index: int, wall_s: float | None = None) -> list[dict]:
        """Message content parts; images are numbered from `first_image_index`.

        With `wall_s`, the parts are laid out the way Codex CLI hands MCP results to the model, which is
        what Neso-18K (and so Neso-27B and our SFT student) saw on every tool turn:
        `Wall time: 1.7529 seconds\nOutput:\n{json}\n`, image, `\n`, image.
        """
        if wall_s is None:
            parts: list[dict] = [{"type": "text", "text": self.text}]
            parts += [{"type": "image", "index": first_image_index + i} for i in range(len(self.images))]
            return parts
        return codex_tool_content(self.text, wall_s, first_image_index, len(self.images))


def codex_tool_content(text: str, wall_s: float, first_image_index: int = 0, num_images: int = 0) -> list[dict]:
    head = f"Wall time: {wall_s:.4f} seconds\nOutput:\n{text.rstrip(chr(10))}" + ("\n" if num_images else "")
    parts: list[dict] = [{"type": "text", "text": head}]
    for i in range(num_images):
        if i:
            parts.append({"type": "text", "text": "\n"})
        parts.append({"type": "image", "index": first_image_index + i})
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

