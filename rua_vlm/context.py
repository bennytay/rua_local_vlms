"""The student's prompt, built the same way in SFT, rollouts, scoring and evaluation.

Neso keeps the whole episode in context (up to 512 images, 64K tokens). A 2B model on a laptop
can't, so the student sees a sliding window:

- a short system prompt and the task,
- the init exchange (environment info), always,
- the last `max_history_turns` exchanges (an exchange = one assistant turn and its tool results),
- images only from the last `keep_observations` tool results (older ones become a text note),
- reasoning only from the current turn, unless `keep_reasoning_turns` > 0.

Because one function builds every prompt, a change here changes train and test together.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

from .chat import Message, content_parts, text_part
from .config import ContextConfig

SYSTEM_PROMPT = (
    "You control a Franka Panda robot arm on a tabletop through tool calls.\n"
    "Each observation has the measured gripper pose and opening, and two RGB images: `main`, a fixed "
    "camera looking across the workspace toward the robot, and `wrist`, a camera on the gripper.\n"
    "Call init first, exactly once. Then look, think briefly, and act with move_to, move_by and "
    "set_gripper. Every action returns task_success and a new observation. The episode ends as soon as "
    "task_success is true, or after 200 actions."
)
TASK_TEMPLATE = "Task: {instruction}"
OMITTED_IMAGE = "[earlier image omitted]"
OMITTED_TURNS = "[{n} earlier steps omitted]"


@dataclass
class Exchange:
    """One assistant message and the tool results that answer it."""

    assistant: Message
    results: list[Message]


def split_exchanges(body: list[Message]) -> list[Exchange]:
    exchanges: list[Exchange] = []
    for m in body:
        role = m.get("role")
        if role == "assistant":
            exchanges.append(Exchange(m, []))
        elif role == "tool":
            if not exchanges:
                raise ValueError("Tool result before any assistant turn")
            exchanges[-1].results.append(m)
        elif role == "user":
            # Mid-episode user text (e.g. a harness notice) rides with the previous exchange.
            if exchanges:
                exchanges[-1].results.append(m)
        else:
            raise ValueError(f"Unexpected role in episode body: {role!r}")
    return exchanges


def _strip_images(message: Message) -> Message:
    parts = content_parts(message.get("content"))
    if not any(p.get("type") == "image" for p in parts):
        return message
    message = copy.copy(message)
    out, last_was_note = [], False
    for p in parts:
        if p.get("type") == "image":
            if not last_was_note:
                out.append(text_part(OMITTED_IMAGE))
            last_was_note = True
        else:
            out.append(p)
            last_was_note = False
    message["content"] = out
    return message


def _strip_reasoning(message: Message) -> Message:
    if not message.get("reasoning_content"):
        return message
    message = copy.copy(message)
    message.pop("reasoning_content", None)
    return message


class ContextBuilder:
    def __init__(self, config: ContextConfig, system_prompt: str = SYSTEM_PROMPT):
        self.cfg = config
        self.system_prompt = system_prompt

    def header(self, instruction: str, omitted: int = 0) -> list[Message]:
        task = TASK_TEMPLATE.format(instruction=instruction.strip())
        if omitted:
            task += "\n" + OMITTED_TURNS.format(n=omitted)
        return [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": task}]

    def build(self, instruction: str, body: list[Message]) -> list[Message]:
        """Prompt for the next assistant turn, given the episode body so far.

        `body` holds the assistant/tool messages after the task (no system or task message).
        """
        exchanges = split_exchanges(body)
        pinned = exchanges[:1]
        rest = exchanges[1:]
        keep = rest[-self.cfg.max_history_turns:] if self.cfg.max_history_turns > 0 else []
        omitted = len(rest) - len(keep)
        kept = pinned + keep

        # Images: only the last `keep_observations` image-bearing results keep their pixels.
        flat: list[Message] = []
        for ex in kept:
            flat.append(ex.assistant)
            flat.extend(ex.results)
        image_msgs = [i for i, m in enumerate(flat)
                      if any(p.get("type") == "image" for p in content_parts(m.get("content")))]
        keep_images = set(image_msgs[-self.cfg.keep_observations:]) if self.cfg.keep_observations > 0 else set()
        assistants = [i for i, m in enumerate(flat) if m.get("role") == "assistant"]
        keep_reasoning = (set(assistants[-self.cfg.keep_reasoning_turns:])
                          if self.cfg.keep_reasoning_turns > 0 else set())

        history = []
        for i, m in enumerate(flat):
            if i in image_msgs and i not in keep_images:
                m = _strip_images(m)
            if m.get("role") == "assistant" and i not in keep_reasoning:
                m = _strip_reasoning(m)
            history.append(m)
        return self.header(instruction, omitted) + history

    def samples(self, instruction: str, body: list[Message]) -> list[tuple[list[Message], Message, int]]:
        """(prompt, target assistant message, index in body) for every assistant turn."""
        out = []
        for i, m in enumerate(body):
            if m.get("role") == "assistant":
                out.append((self.build(instruction, body[:i]), m, i))
        return out
