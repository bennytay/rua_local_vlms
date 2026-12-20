"""Parse raw model text into reasoning, visible content and tool calls.

Servers with a tool parser (vLLM `--tool-call-parser qwen3_coder`, SGLang) return structured
calls, so this is used for raw completions: MLX on the Mac, HF generate, and checking a server's
parse. Qwen3.5/3.8 emit the XML form; JSON (hermes) is accepted as a fallback and flagged.

    <think>...</think>
    text<tool_call>
    <function=move_to>
    <parameter=eef_position>
    [0.45, 0.02, 0.2]
    </parameter>
    </function>
    </tool_call>
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .chat import bare_tool_name

_THINK = re.compile(r"<think>(.*?)</think>", re.S)
_TOOL_BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.S)
_FUNCTION = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.S)
_PARAM = re.compile(r"<parameter=([^>\s]+)>(.*?)(?:</parameter>|(?=<parameter=)|$)", re.S)


@dataclass
class ParsedTurn:
    reasoning: str = ""
    content: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    format: str = "none"  # "xml", "json", "none"
    errors: list[str] = field(default_factory=list)

    @property
    def malformed(self) -> bool:
        return bool(self.errors)


def _value(raw: str):
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


def split_reasoning(text: str) -> tuple[str, str]:
    """Separate thinking from the rest; handles a template that already opened <think>."""
    if "</think>" in text and "<think>" not in text.split("</think>", 1)[0]:
        reasoning, rest = text.split("</think>", 1)
        return reasoning.strip(), rest
    thoughts = _THINK.findall(text)
    return "\n".join(t.strip() for t in thoughts), _THINK.sub("", text)


def parse_output(text: str) -> ParsedTurn:
    reasoning, rest = split_reasoning(text)
    out = ParsedTurn(reasoning=reasoning)
    blocks = _TOOL_BLOCK.findall(rest)
    out.content = _TOOL_BLOCK.sub("", rest).strip()
    for i, block in enumerate(blocks):
        call_id = f"call_{i}"
        fn = _FUNCTION.search(block)
        if fn:
            out.format = "xml"
            args = {name: _value(v) for name, v in _PARAM.findall(fn.group(2))}
            out.tool_calls.append({"id": call_id, "type": "function",
                                   "function": {"name": bare_tool_name(fn.group(1)), "arguments": args}})
            if "</function>" not in block:
                out.errors.append(f"{call_id}: unterminated <function>")
            continue
        try:
            obj = json.loads(block.strip())
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            out.format = "json"
            out.tool_calls.append({"id": call_id, "type": "function",
                                   "function": {"name": bare_tool_name(obj["name"]), "arguments": args}})
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError) as exc:
            out.errors.append(f"{call_id}: unparseable tool call ({type(exc).__name__})")
    return out
