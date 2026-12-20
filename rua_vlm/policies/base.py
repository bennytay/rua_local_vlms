"""Policies map a prompt (messages + the episode's images) to one assistant turn."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from ..chat import Message


@dataclass
class PolicyOutput:
    message: Message  # normalized assistant message (rua_vlm.chat)
    raw: str | None = None  # sampled text, verbatim, for model policies
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float | None = None
    ttft_s: float | None = None
    finish_reason: str | None = None
    format: str | None = None  # which tool-call syntax was parsed (xml / json / none)
    errors: list[str] = field(default_factory=list)

    def stats(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("prompt_tokens", "completion_tokens", "latency_s", "ttft_s",
                                                "finish_reason", "format") if getattr(self, k) is not None} | (
            {"errors": self.errors} if self.errors else {})


class Policy(Protocol):
    name: str

    def act(self, prompt: list[Message], images: list[bytes], tools: list[dict], *, session=None) -> PolicyOutput:
        """`session` is passed for privileged policies (the pilot's scripted expert) only."""
        ...
