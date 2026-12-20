"""A VLM as a policy: render the prompt, generate, parse the tool calls."""

from __future__ import annotations

from dataclasses import replace

from ..chat import Message, assistant_message
from ..parsing import parse_output
from ..render import PromptRenderer, image_list
from .base import PolicyOutput
from .generators import Generator, Sampling


class ModelPolicy:
    def __init__(self, name: str, renderer: PromptRenderer, generator: Generator, sampling: Sampling):
        self.name = name
        self.renderer = renderer
        self.generator = generator
        self.sampling = sampling
        self._calls = 0

    def act(self, prompt: list[Message], images: list[bytes], tools: list[dict], *, session=None) -> PolicyOutput:
        text = self.renderer.render(prompt, tools, add_generation_prompt=True)
        sampling = self.sampling
        if sampling.seed is not None:  # distinct, reproducible seed per call
            sampling = replace(sampling, seed=sampling.seed * 100_003 + self._calls)
        self._calls += 1
        gen = self.generator.generate(text, image_list(prompt, images), sampling)
        parsed = parse_output(gen.text)
        message = assistant_message(parsed.content, parsed.reasoning or None, parsed.tool_calls)
        message["raw"] = gen.text
        return PolicyOutput(
            message=message, raw=gen.text, prompt_tokens=gen.prompt_tokens, completion_tokens=gen.completion_tokens,
            latency_s=gen.latency_s, ttft_s=gen.ttft_s, finish_reason=gen.finish_reason, format=parsed.format,
            errors=parsed.errors,
        )
