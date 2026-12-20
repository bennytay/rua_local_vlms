from rua_vlm.config import ContextConfig
from rua_vlm.context import OMITTED_IMAGE, ContextBuilder


def _body(n_actions: int):
    body = [{"role": "assistant", "content": "", "reasoning_content": "start",
             "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "init", "arguments": {}}}]},
            {"role": "tool", "tool_call_id": "c0", "name": "init",
             "content": [{"type": "text", "text": "{}"}, {"type": "image", "index": 0}, {"type": "image", "index": 1}]}]
    for i in range(1, n_actions + 1):
        body.append({"role": "assistant", "content": "", "reasoning_content": f"r{i}",
                     "tool_calls": [{"id": f"c{i}", "type": "function",
                                     "function": {"name": "move_by", "arguments": {"eef_position_delta": [0, 0, 0.01]}}}]})
        body.append({"role": "tool", "tool_call_id": f"c{i}", "name": "move_by",
                     "content": [{"type": "text", "text": "{}"}, {"type": "image", "index": 2 * i},
                                 {"type": "image", "index": 2 * i + 1}]})
    return body


def _images(messages):
    return [p["index"] for m in messages if isinstance(m.get("content"), list) for p in m["content"] if p["type"] == "image"]


def test_window_keeps_init_last_images_and_no_old_reasoning():
    b = ContextBuilder(ContextConfig(keep_observations=1, max_history_turns=3))
    prompt = b.build("pick up the bowl", _body(6))
    assert prompt[0]["role"] == "system" and "6 - 3" not in prompt[1]["content"]
    assert "[3 earlier steps omitted]" in prompt[1]["content"]
    assert prompt[2]["tool_calls"][0]["function"]["name"] == "init"  # pinned
    assert _images(prompt) == [12, 13]  # only the latest observation's two cameras
    assert any(p.get("text") == OMITTED_IMAGE for m in prompt if isinstance(m.get("content"), list) for p in m["content"])
    assert not any("reasoning_content" in m for m in prompt)
    assert len([m for m in prompt if m["role"] == "assistant"]) == 1 + 3


def test_samples_cover_every_turn():
    b = ContextBuilder(ContextConfig(keep_observations=2, max_history_turns=12))
    samples = b.samples("task", _body(3))
    assert [i for _, _, i in samples] == [0, 2, 4, 6]
    prompt, target, _ = samples[-1]
    assert target["reasoning_content"] == "r3"
    assert _images(prompt) == [2, 3, 4, 5]
