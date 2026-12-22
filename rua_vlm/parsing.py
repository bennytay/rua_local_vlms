"""Raw model text -> visible content and tool calls, in Qwen3.5/3.8's XML form.

    text<tool_call>
    <function=python>
    <parameter=code>
    m = robot.find('agentview', 'black bowl')
    </parameter>
    </function>
    </tool_call>

A call that was cut off or can't be read is reported as an error and never run: half a script could
still move the robot.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

_THINK = re.compile(r"^\s*(?:<think>)?(.*?)</think>", re.S)
_BLOCK = re.compile(r"<tool_call>(.*?)(</tool_call>|$)", re.S)
_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*)</function>", re.S)
_PARAM = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.S)


@dataclass
class ParsedReply:
    content: str = ""
    reasoning: str = ""
    calls: list[tuple[str, dict]] = field(default_factory=list)  # (tool name, arguments)
    errors: list[str] = field(default_factory=list)


def _string_params(tools: list[dict]) -> dict[str, set[str]]:
    out = {}
    for tool in tools:
        fn = tool["function"]
        out[fn["name"]] = {k for k, v in fn["parameters"].get("properties", {}).items() if v.get("type") == "string"}
    return out


def _value(raw: str, is_string: bool):
    # The template puts one newline on each side of a value; anything more belongs to the value
    # (a script's first line may be indented).
    raw = raw.removeprefix("\n").removesuffix("\n")
    if is_string:
        return raw
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def parse_reply(text: str, tools: list[dict]) -> ParsedReply:
    out = ParsedReply()
    thought = _THINK.match(text)
    if thought:
        out.reasoning, text = thought.group(1).strip(), text[thought.end():]
    strings = _string_params(tools)
    for n, (block, closed) in enumerate(_BLOCK.findall(text), 1):
        found = _FUNCTION.search(block)
        if not closed or not found:
            out.errors.append(f"tool call {n} is {'malformed' if closed else 'cut off'}")
            continue
        name, body = found.groups()
        known = strings.get(name, set())
        out.calls.append((name, {k: _value(v, k in known) for k, v in _PARAM.findall(body)}))
    out.content = _BLOCK.sub("", text).strip()
    return out
