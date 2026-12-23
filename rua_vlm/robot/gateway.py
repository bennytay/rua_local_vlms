"""The model behind the harness's agent loop, recording exactly what it was given and what it wrote."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import replace

from . import harness  # noqa: F401  (puts rua_harness on the path)

from rua_harness.runtime.llm import GatewayError, Reply  # isort: skip

from ..episodes import Turn  # isort: skip
from ..generate import Generator, PromptRefused, Sampling  # isort: skip
from ..parsing import parse_reply  # isort: skip
from ..render import PromptRenderer  # isort: skip

log = logging.getLogger(__name__)
RETRY_WAITS_S = (2, 5, 15, 30)


class RecordingGateway:
    """Has the methods the harness calls on its own gateways: `ask`, `settings`, `close`, `lost_s`."""

    def __init__(self, generator: Generator, renderer: PromptRenderer, sampling: Sampling,
                 give_up_after: int | None = None):
        self.generator, self.renderer, self.sampling = generator, renderer, sampling
        self.give_up_after = give_up_after  # end the episode after this many failed scripts in a row
        self.turns: list[Turn] = []
        self.images: list[bytes] = []
        self._index: dict[bytes, int] = {}  # image -> its place in `images`
        self.prompt_refused = self.gave_up = False
        self.lost_s = 0.0  # the harness gives this time back to the episode's budget

    def ask(self, messages: list[dict], tools: list[dict], *, deadline: float | None = None, stop=None) -> Reply:
        if self.give_up_after and failed_in_a_row(messages) >= self.give_up_after:
            self.gave_up = True
            log.warning("giving up: the last %d scripts all failed", self.give_up_after)
            raise GatewayError("too many failed scripts in a row", "stopped")
        prompt, images = self.renderer.render(messages, tools)
        start = time.monotonic()
        out = self._generate(prompt, images, deadline)
        parsed = parse_reply(out.text, tools)
        names = [name for name, _ in parsed.calls]
        code = parsed.calls[0][1].get("code") if names == ["python"] and not parsed.errors else None
        self.turns.append(Turn(
            prompt=prompt, images=[self._store(i) for i in images], reply=out.text, calls=names, code=code,
            error="; ".join(parsed.errors) or None, finish_reason=out.finish_reason,
            prompt_tokens=out.prompt_tokens, completion_tokens=out.completion_tokens, latency_s=out.latency_s))
        calls = [{"id": f"call_{len(self.turns)}_{i}", "type": "function",
                  "function": {"name": name, "arguments": json.dumps(args)}}
                 for i, (name, args) in enumerate(parsed.calls)]
        usage = {"prompt": out.prompt_tokens or 0, "completion": out.completion_tokens or 0}
        return Reply(text=parsed.content, calls=calls, finish_reason=out.finish_reason, usage=usage,
                     reasoning=parsed.reasoning or None, seconds=time.monotonic() - start)

    def preread(self, system: str, tools: list[dict]) -> None:
        """Let a generator that remembers what it read (the Mac's) read what every prompt starts with."""
        if hasattr(self.generator, "preread"):
            a, b = (self.renderer.render([{"role": "system", "content": system}, {"role": "user", "content": text}], tools)[0]
                    for text in ("a", "b"))
            self.generator.preread(os.path.commonprefix([a, b]))

    def _generate(self, prompt: str, images: list[bytes], deadline: float | None):
        sampling = self.sampling
        if sampling.seed is not None:  # a distinct, reproducible seed for every turn
            sampling = replace(sampling, seed=sampling.seed + len(self.turns))
        for wait in (*RETRY_WAITS_S, None):
            start = time.monotonic()
            try:
                return self.generator.generate(prompt, images, sampling)
            except PromptRefused as exc:
                self.prompt_refused = True
                raise GatewayError(f"the model server refused the prompt: {exc}", "refused") from exc
            except Exception as exc:  # noqa: BLE001 - servers restart and time out in many ways
                if wait is None or (deadline is not None and time.monotonic() + wait > deadline):
                    raise GatewayError(f"the model server keeps failing: {type(exc).__name__}: {exc}",
                                       "failing") from exc
                log.warning("model request failed (%s: %s); retrying in %d s", type(exc).__name__, exc, wait)
                time.sleep(wait)
                self.lost_s += time.monotonic() - start

    def _store(self, image: bytes) -> int:
        if image not in self._index:
            self._index[image] = len(self.images)
            self.images.append(image)
        return self._index[image]

    def settings(self) -> dict:
        # The renderer's model only supplies the chat format; Player.label says who played.
        return {"chat_format": self.renderer.model, "temperature": self.sampling.temperature, "top_p": self.sampling.top_p,
                "max_new_tokens": self.sampling.max_new_tokens}

    def close(self) -> None:
        pass


def failed_in_a_row(messages: list[dict]) -> int:
    """How many of the latest scripts ended in a Python error (as the harness reports it to the model)."""
    count = 0
    for message in reversed(messages):
        if message["role"] == "tool":
            if not any(sign in str(message["content"]) for sign in ("Traceback (cell lines)", 'File "<cell')):
                break
            count += 1
    return count
