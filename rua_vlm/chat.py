"""Chat messages in one normalized form, shared by Neso-18K, rollouts, SFT, scoring and eval.

Messages follow the Hugging Face chat format that Qwen's templates render:

    {"role": "system" | "user", "content": str | [part, ...]}
    {"role": "assistant", "content": str, "reasoning_content": str | None,
     "tool_calls": [{"id": str, "type": "function", "function": {"name": str, "arguments": dict}}]}
    {"role": "tool", "tool_call_id": str, "name": str, "content": [part, ...]}

A part is {"type": "text", "text": str} or {"type": "image", "index": int}. `index` points into
the episode's image list (the Neso-18K convention: the k-th image part is images[k]), so
messages stay small JSON and images are stored once as PNG bytes.
"""

from __future__ import annotations

import copy
import io
import json
import re
from collections.abc import Iterator
from typing import Any

Message = dict[str, Any]

# Codex exposes MCP tools under a namespace; the student uses the bare MCP tool names.
_NAMESPACE = re.compile(r"^(?:mcp__[A-Za-z0-9_-]+?__|[A-Za-z0-9_-]+[./])")


def bare_tool_name(name: str) -> str:
    """`mcp__robot__move_to`, `robot.move_to`, `robot/move_to` -> `move_to`."""
    return _NAMESPACE.sub("", name, count=1)


def text_part(text: str) -> dict:
    return {"type": "text", "text": text}


def image_part(index: int) -> dict:
    return {"type": "image", "index": int(index)}


def content_parts(content: Any) -> list[dict]:
    """Any message content as a list of parts."""
    if content is None:
        return []
    if isinstance(content, str):
        return [text_part(content)] if content else []
    return list(content)


def content_text(content: Any) -> str:
    return "".join(p.get("text", "") for p in content_parts(content) if p.get("type") == "text")


def image_indices(messages: list[Message]) -> list[int]:
    """Image indices in dialogue order (the order the processor consumes them)."""
    return [p["index"] for m in messages for p in content_parts(m.get("content")) if p.get("type") == "image"]


def normalize_tool_call(call: dict, *, default_id: str) -> dict:
    """OpenAI / HF / flat tool-call dicts -> {"id", "type", "function": {"name", "arguments": dict}}."""
    fn = call.get("function", call)
    args = fn.get("arguments", fn.get("parameters", {}))
    if isinstance(args, str):
        args = json.loads(args) if args.strip() else {}
    if not isinstance(args, dict):
        raise ValueError(f"Tool-call arguments must be an object, got {type(args).__name__}")
    return {
        "id": str(call.get("id") or default_id),
        "type": "function",
        "function": {"name": bare_tool_name(str(fn["name"])), "arguments": args},
    }


def assistant_message(content: str = "", reasoning: str | None = None, tool_calls: list[dict] | None = None) -> Message:
    msg: Message = {"role": "assistant", "content": content or ""}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        msg["tool_calls"] = [normalize_tool_call(c, default_id=f"call_{i}") for i, c in enumerate(tool_calls)]
    return msg


def assistant_indices(messages: list[Message]) -> list[int]:
    return [i for i, m in enumerate(messages) if m.get("role") == "assistant"]


def for_template(messages: list[Message], images: list[Any]) -> list[Message]:
    """Resolve image indices to the objects a HF processor accepts ({"type": "image", "image": x}).

    Tool-call arguments stay dicts: Qwen3.5 templates render them as XML parameters and Qwen2.5
    templates JSON-encode them, both from a dict.
    """
    out = []
    for m in messages:
        m = copy.copy(m)
        parts = m.get("content")
        if isinstance(parts, list):
            m["content"] = [
                {"type": "image", "image": images[p["index"]]} if p.get("type") == "image" else p for p in parts
            ]
        out.append(m)
    return out


def decode_png(data: bytes):
    from PIL import Image

    return Image.open(io.BytesIO(data)).convert("RGB")


def encode_png(image) -> bytes:
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def walk_parts(messages: list[Message]) -> Iterator[tuple[int, int, dict]]:
    """(message index, part index, part) for every list-content part."""
    for i, m in enumerate(messages):
        content = m.get("content")
        if isinstance(content, list):
            for j, p in enumerate(content):
                yield i, j, p
