"""The harness's conversation -> the exact prompt text and images a model sees.

We apply the chat template ourselves, not the server, and store the resulting text with every reply.
SFT, teacher scoring and the Mac benchmark then reuse that text as it was, so no stage can render the
conversation differently from another.

Only a tokenizer (its jinja template) is needed here, not torch.
"""

from __future__ import annotations

import base64
import json
import threading
from typing import Any

EOS = "<|im_end|>"
IMAGE_PAD = "<|image_pad|>"


class PromptRenderer:
    """Teacher and student share one template, the teacher's: Semi-OPD compares them token by token."""

    def __init__(self, model: str, *, enable_thinking: bool = False):
        self.model = model
        self.enable_thinking = enable_thinking
        self._tokenizer = None
        self._lock = threading.Lock()

    @property
    def tokenizer(self):
        # Loaded once under a lock: callers share a renderer across threads, and transformers' lazy
        # imports race ("cannot import name 'AutoTokenizer' from 'transformers'", GPU smoke test).
        if self._tokenizer is None:
            with self._lock:
                if self._tokenizer is None:
                    from transformers import AutoTokenizer

                    self._tokenizer = AutoTokenizer.from_pretrained(self.model)
        return self._tokenizer

    def render(self, messages: list[dict], tools: list[dict] | None) -> tuple[str, list[bytes]]:
        """(prompt text ending where the reply starts, images in placeholder order)."""
        converted, images = from_openai(messages)
        text = self.tokenizer.apply_chat_template(converted, tools=tools, tokenize=False, add_generation_prompt=True,
                                                  enable_thinking=self.enable_thinking)
        if text.count(IMAGE_PAD) != len(images):
            raise ValueError(f"the template made {text.count(IMAGE_PAD)} placeholders for {len(images)} images")
        return text, images


def from_openai(messages: list[dict]) -> tuple[list[dict], list[bytes]]:
    """OpenAI chat messages (data-URI images, JSON-string arguments) in the form Qwen's templates take."""
    out: list[dict] = []
    images: list[bytes] = []
    for message in messages:
        message = dict(message)
        if isinstance(message.get("content"), list):
            parts = []
            for part in message["content"]:
                if part["type"] == "image_url":
                    images.append(_data_uri(part["image_url"]["url"]))
                    part = {"type": "image"}
                parts.append(part)
            message["content"] = parts
        elif message.get("content") is None:
            message["content"] = ""
        if message.get("tool_calls"):
            message["tool_calls"] = [{**c, "function": {"name": c["function"]["name"],
                                                        "arguments": _arguments(c["function"]["arguments"])}}
                                     for c in message["tool_calls"]]
        out.append(message)
    return out, images


def _data_uri(url: str) -> bytes:
    head, sep, data = url.partition(";base64,")
    if not sep or not head.startswith("data:"):
        raise ValueError(f"expected an inline image, got {url[:40]!r}")
    return base64.b64decode(data)


def _arguments(value: Any) -> dict:
    return json.loads(value or "{}") if isinstance(value, str) else dict(value or {})


def image_data_uri(data: bytes) -> str:
    kind = "png" if data.startswith(b"\x89PNG") else "jpeg"
    return f"data:image/{kind};base64,{base64.b64encode(data).decode()}"
