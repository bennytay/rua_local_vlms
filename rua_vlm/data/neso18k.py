"""Convert Neso-18K (molinx-ai/Neso-18K, MIT) into our episode format.

Neso-18K rows are (id, images, messages): `messages` is the whole dialogue as a JSON string, and
the k-th content block with type "image" is images[k]. The dialogue was recorded through Codex,
so it opens with Codex's system/developer instructions, a user message with Codex's own
<environment_context> block, and then a user message that wraps the task in one of about
20 wordings ("You are assigned this robot task:\n{task}\n\nUse the tools provided ..."). Tool names may
carry a Codex MCP namespace.

Conversion keeps the episode body (assistant turns with reasoning and tool calls, tool results
with images), strips namespaces, and moves the task into meta. Codex's prefix is saved once to
`teacher_prefix.json`: teacher scoring puts it back so Neso-27B scores in its training context.

The dataset card does not spell out the message schema, so the normaliser accepts the common
variants (string or list content, `reasoning_content` / `reasoning` / `thinking`, OpenAI or flat
tool calls, `tool` or `function` roles) and `inspect_rows` prints what a shard actually holds.
Run `rua neso18k inspect` on one shard before converting all 45 GB.
"""

from __future__ import annotations

import json
import logging
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from ..chat import (
    Message,
    bare_tool_name,
    content_parts,
    content_text,
    image_part,
    normalize_tool_call,
    text_part,
)
from ..episodes import Episode, EpisodeWriter, _image_bytes, shard_paths

log = logging.getLogger(__name__)

# Neso-18K words the task message in about 20 ways (tests/test_neso18k.py lists them). In all of them the
# task has a line to itself, sometimes after a label; the other lines are headings or name the MCP server.
_TASK_LABEL = re.compile(r"(?:robot task|task to complete|task):\s*", re.I)
_MCP_SERVER = "`robot`"
# A user message that is nothing but one <tag>...</tag> block is Codex context, not the task.
_CONTEXT_BLOCK = re.compile(r"\s*<(?P<tag>\w+)>.*</(?P=tag)>\s*", re.S)
_REASONING_KEYS = ("reasoning_content", "reasoning", "thinking")
_PREFIX_ROLES = ("system", "developer")


class ConversionError(ValueError):
    pass


def extract_instruction(text: str) -> str:
    """The bare task from a Neso-18K task message. Raises if it is not clear which line that is."""
    lines = [line.strip() for line in text.splitlines()]
    tasks = [line for line in lines
             if line and _MCP_SERVER not in line and not line.startswith("#") and not line.endswith(":")]
    if len(tasks) != 1:
        raise ConversionError(f"cannot find the task in {text[:200]!r}")
    return _TASK_LABEL.sub("", tasks[0], count=1) if _TASK_LABEL.match(tasks[0]) else tasks[0]


def _reasoning(message: dict) -> str | None:
    for key in _REASONING_KEYS:
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, list):  # reasoning items with summary/text parts
            text = "".join(p.get("text", "") for p in value if isinstance(p, dict))
            if text.strip():
                return text.strip()
    return None


class _ImageCursor:
    """Maps the k-th image block of the raw dialogue to the k-th image, and renumbers for the body."""

    def __init__(self, images: list[bytes]):
        self.images = images
        self.raw_index = 0
        self.body_images: list[bytes] = []

    def take(self, keep: bool) -> int | None:
        if self.raw_index >= len(self.images):
            raise ConversionError("More image blocks than images")
        data = self.images[self.raw_index]
        self.raw_index += 1
        if not keep:
            return None
        self.body_images.append(data)
        return len(self.body_images) - 1


def _parts(content: Any, cursor: _ImageCursor, keep_images: bool) -> list[dict]:
    out = []
    for part in content_parts(content):
        if isinstance(part, str):
            out.append(text_part(part))
            continue
        kind = part.get("type")
        if kind in ("image", "image_url", "input_image"):
            index = cursor.take(keep_images)
            if index is not None:
                out.append(image_part(index))
        elif kind in ("text", "input_text", "output_text"):
            out.append(text_part(part.get("text", "")))
        else:
            raise ConversionError(f"Unsupported content part type {kind!r}")
    return out


def convert_row(row: dict) -> tuple[Episode, list[Message]]:
    """One Neso-18K row -> (episode, Codex prefix messages)."""
    messages = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
    images = [_image_bytes(x) for x in (row.get("images") or [])]
    cursor = _ImageCursor(images)
    prefix: list[Message] = []
    instruction = None
    body: list[Message] = []
    call_ids: dict[str, str] = {}

    for i, m in enumerate(messages):
        role = m.get("role")
        if instruction is None:
            if role in _PREFIX_ROLES:
                prefix.append({"role": role, "content": content_text(m.get("content"))})
                _parts(m.get("content"), cursor, keep_images=False)
                continue
            if role == "user":
                text = content_text(m.get("content"))
                if not _CONTEXT_BLOCK.fullmatch(text):
                    instruction = extract_instruction(text)
                prefix.append({"role": "user", "content": text})
                _parts(m.get("content"), cursor, keep_images=False)
                continue
            raise ConversionError(f"message {i}: {role!r} before the task message")
        if role == "assistant":
            calls = [normalize_tool_call(c, default_id=f"call_{i}_{j}") for j, c in enumerate(m.get("tool_calls") or [])]
            for c in calls:
                call_ids[c["id"]] = c["function"]["name"]
            msg: Message = {"role": "assistant", "content": content_text(m.get("content"))}
            if (r := _reasoning(m)) is not None:
                msg["reasoning_content"] = r
            if calls:
                msg["tool_calls"] = calls
            body.append(msg)
        elif role in ("tool", "function"):
            call_id = str(m.get("tool_call_id") or m.get("id") or "")
            name = m.get("name") or call_ids.get(call_id, "")
            body.append({"role": "tool", "tool_call_id": call_id, "name": bare_tool_name(str(name)),
                         "content": _parts(m.get("content"), cursor, keep_images=True)})
        elif role == "user":
            body.append({"role": "user", "content": _parts(m.get("content"), cursor, keep_images=True)})
        elif role in _PREFIX_ROLES:
            # Late developer text: Neso's adapter turns it into user text; do the same.
            body.append({"role": "user", "content": [text_part(content_text(m.get("content")))]})
        else:
            raise ConversionError(f"message {i}: unknown role {role!r}")

    if instruction is None:
        raise ConversionError("no task message")
    if cursor.raw_index != len(images):
        raise ConversionError(f"{len(images)} images but {cursor.raw_index} image blocks")
    meta = {
        "source": "neso18k",
        "instruction": instruction,
        "success": True,  # Neso-18K holds successful trajectories only
        "kind": _kind(row, instruction),
        "num_turns": sum(m["role"] == "assistant" for m in body),
        "num_actions": sum(c["function"]["name"] in ("move_to", "move_by", "set_gripper")
                           for m in body if m["role"] == "assistant" for c in m.get("tool_calls", [])),
    }
    return Episode(id=str(row["id"]), messages=body, images=cursor.body_images, meta=meta), prefix


def tool_name_prefix(row: dict) -> str:
    """The namespace Codex put in front of MCP tool names (e.g. "mcp__robot__"), or ""."""
    messages = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
    for m in messages:
        for c in m.get("tool_calls") or []:
            raw = str(c.get("function", c).get("name", ""))
            bare = bare_tool_name(raw)
            return raw[: len(raw) - len(bare)]
    return ""


def _kind(row: dict, instruction: str) -> str:
    """full / pick / place. Neso-18K mixes 16,954 full tasks with 609 pick and 686 place subtasks."""
    text = instruction.lower()
    if " and place " in text or " and put " in text:
        return "full"
    if text.startswith(("pick", "grasp", "lift")):
        return "pick"
    if text.startswith(("place", "put")):
        return "place"
    return "full"


def iter_raw_rows(source: str, limit: int | None = None) -> Iterator[dict]:
    seen = 0
    for file in shard_paths(source):
        for batch in pq.ParquetFile(file).iter_batches(batch_size=8):
            for row in batch.to_pylist():
                yield row
                seen += 1
                if limit is not None and seen >= limit:
                    return


def convert(source: str, output: str, *, limit: int | None = None, shard_size: int = 200) -> dict[str, Any]:
    out = Path(output)
    stats: Counter = Counter()
    prefix_saved = False  # always rewritten, so a prefix from an older conversion cannot linger
    with EpisodeWriter(out, shard_size=shard_size) as writer:
        for row in iter_raw_rows(source, limit):
            try:
                episode, prefix = convert_row(row)
            except (ConversionError, KeyError, TypeError, json.JSONDecodeError) as exc:
                stats["failed"] += 1
                log.warning("skip %s: %s", row.get("id"), exc)
                continue
            if not prefix_saved:
                out.mkdir(parents=True, exist_ok=True)
                (out / "teacher_prefix.json").write_text(json.dumps(
                    {"messages": prefix[:-1], "task_message": prefix[-1]["content"],
                     "instruction": episode.instruction, "tool_prefix": tool_name_prefix(row),
                     "source_id": episode.id}, indent=2, ensure_ascii=False))
                prefix_saved = True
            writer.write(episode)
            stats["converted"] += 1
            stats[f"kind_{episode.meta['kind']}"] += 1
            stats["turns"] += episode.meta["num_turns"]
            stats["images"] += len(episode.images)
    return dict(stats)


def inspect_rows(source: str, n: int = 3) -> str:
    """Human-readable structure of the first rows: roles, keys, part types, tool names."""
    lines = []
    for row in iter_raw_rows(source, n):
        msgs = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
        lines.append(f"== {row['id']}: {len(msgs)} messages, {len(row.get('images') or [])} images")
        for i, m in enumerate(msgs[:12]):
            parts = content_parts(m.get("content"))
            kinds = Counter(p.get("type") if isinstance(p, dict) else "str" for p in parts)
            calls = [(c.get("function", c).get("name")) for c in (m.get("tool_calls") or [])]
            preview = content_text(m.get("content"))[:120].replace("\n", " | ")
            lines.append(f"  [{i}] role={m.get('role')} keys={sorted(m)} parts={dict(kinds)} calls={calls} :: {preview}")
        roles = Counter(m.get("role") for m in msgs)
        lines.append(f"  roles: {dict(roles)}")
    return "\n".join(lines)
