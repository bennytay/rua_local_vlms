"""Chat-template rendering, done by us rather than by a server, so every stage sees the same text.

Rollouts, SFT, teacher scoring and the Mac benchmark all go through `PromptRenderer.render`.
Servers then only have to run raw text + images (SGLang `/generate`, MLX, HF `generate`), which
removes a whole class of "the server rendered the template differently" bugs.

Only a tokenizer (jinja template) is needed here, not torch, so this also runs in the simulator venv.
"""

from __future__ import annotations

import threading
from typing import Any

from .chat import Message, for_template


class PromptRenderer:
    def __init__(self, model: str, *, enable_thinking: bool = True, template_kwargs: dict | None = None):
        self.model = model
        self.enable_thinking = enable_thinking
        self.template_kwargs = dict(template_kwargs or {})
        self._tokenizer = None
        self._lock = threading.Lock()

    @property
    def tokenizer(self):
        # Loaded once under a lock: teacher scoring renders from many threads, and both
        # functools.cached_property (no lock since Python 3.12) and transformers' lazy imports race
        # there ("cannot import name 'AutoTokenizer' from 'transformers'" in the GPU smoke test).
        if self._tokenizer is None:
            with self._lock:
                if self._tokenizer is None:
                    from transformers import AutoTokenizer

                    self._tokenizer = AutoTokenizer.from_pretrained(self.model)
        return self._tokenizer

    @property
    def image_token(self) -> str:
        return "<|image_pad|>"

    def render(self, messages: list[Message], tools: list[dict] | None, *, add_generation_prompt: bool = True) -> str:
        """Template text; image parts become the model's vision placeholders (one per image)."""
        placeholders = [None] * (1 + max((p["index"] for m in messages if isinstance(m.get("content"), list)
                                          for p in m["content"] if p.get("type") == "image"), default=-1))
        text = self.tokenizer.apply_chat_template(
            for_template(messages, placeholders), tools=tools, tokenize=False,
            add_generation_prompt=add_generation_prompt, enable_thinking=self.enable_thinking,
            **self.template_kwargs,
        )
        if not isinstance(text, str):
            raise TypeError("Chat template did not return a string")
        return text

    def split_target(self, prompt: list[Message], target: Message, tools: list[dict] | None) -> tuple[str, str]:
        """(prompt text with generation prompt, target text) for one assistant turn.

        The target text is what the model should produce: the rendered assistant turn after the
        generation prompt, up to and including its end-of-turn token.
        """
        head = self.render(prompt, tools, add_generation_prompt=True)
        full = self.render([*prompt, target], tools, add_generation_prompt=False)
        if not full.startswith(head):
            raise ValueError("Chat template is not prefix-stable for this turn; cannot isolate the target")
        tail = full[len(head):]
        end = tail.find(self.eos_text)
        if end < 0:
            raise ValueError("Rendered assistant turn has no end-of-turn token")
        return head, tail[: end + len(self.eos_text)]

    @property
    def eos_text(self) -> str:
        return "<|im_end|>"

    def count_tokens(self, text: str) -> int:
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])


def raw_target(raw_completion: str, eos_text: str = "<|im_end|>") -> str:
    """A sampled completion as a training target (servers strip the stop token)."""
    return raw_completion if raw_completion.endswith(eos_text) else raw_completion + eos_text


def image_list(prompt: list[Message], images: list[Any]) -> list[Any]:
    """The images a rendered prompt consumes, in placeholder order."""
    return [images[p["index"]] for m in prompt if isinstance(m.get("content"), list)
            for p in m["content"] if p.get("type") == "image"]
