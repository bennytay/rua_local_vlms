"""Small stand-ins shared by the tests."""

from __future__ import annotations

import io

from PIL import Image

from rua_vlm.episodes import Episode, Turn

TOOLS = [
    {"type": "function", "function": {"name": "python", "description": "Run code.", "parameters": {
        "type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]}}},
    {"type": "function", "function": {"name": "finish", "description": "Stop.", "parameters": {
        "type": "object", "properties": {"status": {"type": "string"}}, "required": ["status"]}}},
]


def python_call(code: str) -> str:
    return f"<tool_call>\n<function=python>\n<parameter=code>\n{code}\n</parameter>\n</function>\n</tool_call>"


def jpeg(shade: int = 0, size: int = 8) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (size, size), (shade, shade, shade)).save(buf, format="JPEG")
    return buf.getvalue()


def turn(code: str = "print(1)", images: tuple[int, ...] = (0,), **changes) -> Turn:
    pads = "<|vision_start|><|image_pad|><|vision_end|>" * len(images)
    return Turn(**{"prompt": f"<|im_start|>user\npick up the bowl{pads}<|im_end|>\n<|im_start|>assistant\n",
                   "images": list(images), "reply": python_call(code), "calls": ["python"], "code": code,
                   "finish_reason": "stop", "prompt_tokens": 100, "completion_tokens": 20, **changes})


def episode(name: str = "t0/s1000000/black", *, success: bool = True, turns: list[Turn] | None = None,
            task: int = 0, end: str = "turn_limit") -> Episode:
    turns = [turn(), turn("print(2)", (0, 1))] if turns is None else turns
    return Episode(name, turns, [jpeg(10), jpeg(200)], {
        "success": success, "end": end, "seconds": 60.0, "spec": {"task": task, "seed": 0, "colour": "black"}})
