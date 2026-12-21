"""Step 0 checks: cheap, and each one guards an assumption a later $-spending step relies on.

1. Teacher and student share a tokenizer (Semi-OPD compares their distributions token by token).
2. The student's chat template is prefix-stable (SFT and distillation mask the target by prefix).
3. Neso-18K's tool calls use the tool names and arguments our tools publish.
4. (--live) Our in-process LIBERO session returns tool text with the same structure as Neso-18K.
"""

from __future__ import annotations

import json
import logging
from collections import Counter

from .config import StudyConfig
from .context import ContextBuilder
from .tools import TOOL_NAMES, get_tools

log = logging.getLogger(__name__)


def _report(name: str, ok: bool, detail: str = "") -> bool:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    return ok


def check_tokenizers(cfg: StudyConfig) -> bool:
    from transformers import AutoTokenizer

    s = AutoTokenizer.from_pretrained(cfg.model.student)
    t = AutoTokenizer.from_pretrained(cfg.model.teacher)
    sv, tv = s.get_vocab(), t.get_vocab()
    same = sv == tv
    detail = f"student {len(sv)} tokens, teacher {len(tv)}"
    if not same:
        diff = len(set(sv.items()) ^ set(tv.items()))
        detail += f", {diff} (token, id) pairs differ"
    return _report("teacher and student vocabularies match", same, detail)


def check_template(cfg: StudyConfig) -> bool:
    from .render import PromptRenderer

    renderer = PromptRenderer(cfg.model.student, enable_thinking=cfg.model.enable_thinking)
    body = [
        {"role": "assistant", "content": "", "reasoning_content": "Start.",
         "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "init", "arguments": {}}}]},
        {"role": "tool", "tool_call_id": "c0", "name": "init",
         "content": [{"type": "text", "text": "{}"}, {"type": "image", "index": 0}, {"type": "image", "index": 1}]},
        {"role": "assistant", "content": "", "reasoning_content": "Move.",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "move_to", "arguments": {"eef_position": [0.4, 0.0, 0.2]}}}]},
    ]
    builder = ContextBuilder(cfg.context)
    try:
        for prompt, target, _ in builder.samples("pick up the bowl", body):
            head, tail = renderer.split_target(prompt, target, get_tools(cfg.context.tools))
        ok, detail = True, f"target ends with {tail[-12:]!r}"
    except ValueError as exc:
        ok, detail = False, str(exc)
    return _report("student chat template is prefix-stable", ok, detail)


def check_dataset_tools(episodes: str, n: int = 50) -> bool:
    from .episodes import read_episodes

    names, arg_keys = Counter(), Counter()
    for i, e in enumerate(read_episodes(episodes, with_images=False)):
        if i >= n:
            break
        for m in e.messages:
            for c in m.get("tool_calls", []) if m.get("role") == "assistant" else []:
                names[c["function"]["name"]] += 1
                arg_keys.update(f"{c['function']['name']}.{k}" for k in c["function"]["arguments"])
    unknown = {k: v for k, v in names.items() if k not in (*TOOL_NAMES, "get_environment_info")}
    published = {f"{t['function']['name']}.{p}" for t in get_tools("compact") for p in t["function"]["parameters"]["properties"]}
    stray = {k: v for k, v in arg_keys.items() if k not in published}
    ok = not unknown and not stray
    return _report("Neso-18K tool calls match our tools", ok,
                   f"calls {dict(names)}" + (f"; unknown tools {unknown}" if unknown else "")
                   + (f"; unknown arguments {stray}" if stray else ""))


def _shape(value) -> object:
    if isinstance(value, dict):
        return {k: _shape(v) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [_shape(value[0])] if value else []
    return type(value).__name__


def check_live_format(episodes: str | None) -> bool:
    from .sim.neso_libero import NesoLiberoSession

    with NesoLiberoSession("libero_spatial", 0, 0) as s:
        init = s.call("init", {})
        move = s.call("move_by", {"eef_position_delta": [0.0, 0.0, 0.01]})
    ok = not init.is_error and not move.is_error and len(init.images) == 2
    detail = f"init images {len(init.images)}, move error={move.is_error}"
    if ok and episodes:
        from .episodes import read_episodes

        e = next(read_episodes(episodes, with_images=False))
        tool_texts = [p["text"] for m in e.messages if m["role"] == "tool" for p in m["content"] if p["type"] == "text"]
        try:
            # Neso-18K tool text is Codex CLI's wrapper around the MCP result: "Wall time: ...\nOutput:\n{json}".
            # The rollout loop adds the same wrapper (ToolResult.content); compare the JSON inside it.
            moves = [t for t in tool_texts if t.startswith("Wall time:")]
            data_shape = _shape(json.loads(moves[1].split("Output:\n", 1)[1])) if len(moves) > 1 else None
            live_shape = _shape(json.loads(move.text))
            wrapped = move.content(0, wall_s=0.5)
            if not (wrapped[0]["text"].startswith("Wall time: 0.5000 seconds\nOutput:\n{")
                    and [p["type"] for p in wrapped] == ["text", "image", "text", "image"]):
                ok, detail = False, f"rollout tool content is not laid out like Neso-18K: {wrapped}"
                return _report("live LIBERO session matches Neso's tool format", ok, detail)
            ok = data_shape == live_shape
            detail += f"; action result structure {'matches' if ok else 'differs from'} Neso-18K"
            if not ok:
                detail += f"\n  live: {live_shape}\n  data: {data_shape}"
        except json.JSONDecodeError:
            ok, detail = False, "Neso-18K tool text is not JSON; inspect it with `rua neso18k inspect`"
    return _report("live LIBERO session matches Neso's tool format", ok, detail)


def run_checks(cfg: StudyConfig, *, episodes: str | None = None, live: bool = False) -> bool:
    results = []
    for fn in (check_tokenizers, check_template):
        try:
            results.append(fn(cfg))
        except Exception as exc:  # noqa: BLE001 - report every check, don't stop at the first
            results.append(_report(fn.__name__, False, f"{type(exc).__name__}: {exc}"))
    if episodes:
        results.append(check_dataset_tools(episodes))
    if live:
        results.append(check_live_format(episodes))
    return all(results)
