import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from rua_vlm.data.neso18k import ConversionError, convert, convert_row, extract_instruction, inspect_rows
from rua_vlm.episodes import read_episodes

TASK = "pick up the black bowl on the ramekin and place it on the plate"
ENVIRONMENT = "<environment_context>\n  <cwd>/workspace</cwd>\n</environment_context>"
TASK_MESSAGE = (f"You are assigned this robot task:\n{TASK}\n\nUse the tools provided by the configured MCP "
                "server `robot` to access and control the robot and complete this task.")


def _row(i=1):
    obs = [{"type": "text", "text": '{"task_success": false, "observation": {}}'},
           {"type": "image", "image": "x"}, {"type": "image", "image": "y"}]
    messages = [
        {"role": "system", "content": "You are Codex."},
        {"role": "developer", "content": [{"type": "text", "text": "Sandbox rules."}]},
        {"role": "user", "content": ENVIRONMENT},
        {"role": "user", "content": TASK_MESSAGE},
        {"role": "assistant", "content": "", "reasoning_content": "Initialise first.",
         "tool_calls": [{"id": "a", "type": "function", "function": {"name": "mcp__robot__init", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": obs},
        {"role": "assistant", "content": "", "reasoning": "Go down.",
         "tool_calls": [{"id": "b", "type": "function", "function": {
             "name": "mcp__robot__move_by", "arguments": json.dumps({"eef_position_delta": [0, 0, -0.02]})}}]},
        {"role": "tool", "tool_call_id": "b", "content": obs},
        {"role": "assistant", "content": "Done."},
    ]
    return {"id": f"sft-{i:06d}", "messages": json.dumps(messages),
            "images": [{"bytes": bytes([k]), "path": None} for k in range(4)]}


def test_convert_row():
    episode, prefix = convert_row(_row())
    assert episode.instruction == TASK
    assert [m["role"] for m in prefix] == ["system", "developer", "user", "user"]
    roles = [m["role"] for m in episode.messages]
    assert roles == ["assistant", "tool", "assistant", "tool", "assistant"]
    assert episode.messages[0]["tool_calls"][0]["function"] == {"name": "init", "arguments": {}}
    assert episode.messages[2]["reasoning_content"] == "Go down."
    assert episode.messages[1]["name"] == "init"
    assert [p["index"] for p in episode.messages[3]["content"] if p["type"] == "image"] == [2, 3]
    assert episode.images == [bytes([k]) for k in range(4)]
    assert episode.meta["kind"] == "full" and episode.meta["num_actions"] == 1


def test_convert_shard(tmp_path):
    table = pa.Table.from_pylist([_row(1), _row(2)])
    pq.write_table(table, tmp_path / "train-00000.parquet")
    stats = convert(str(tmp_path / "train-00000.parquet"), str(tmp_path / "out"))
    assert stats["converted"] == 2
    prefix = json.loads((tmp_path / "out" / "teacher_prefix.json").read_text())
    assert prefix["tool_prefix"] == "mcp__robot__" and prefix["instruction"] == TASK
    assert prefix["task_message"] == TASK_MESSAGE
    assert prefix["messages"][-1] == {"role": "user", "content": ENVIRONMENT}
    assert len(list(read_episodes(tmp_path / "out"))) == 2
    assert "roles" in inspect_rows(str(tmp_path / "train-00000.parquet"), 1)


def test_prompts_contain_the_task(tmp_path, monkeypatch):
    """Neso-18K opens with an <environment_context> user message; neither prompt may take it as the task."""
    from rua_vlm.config import ContextConfig
    from rua_vlm.context import ContextBuilder
    from rua_vlm.train.teacher import TeacherContext

    monkeypatch.setattr("rua_vlm.tools.neso_tools", lambda: [])  # `neso` is not installed in CI
    pq.write_table(pa.Table.from_pylist([_row()]), tmp_path / "train-00000.parquet")
    out = tmp_path / "out"
    out.mkdir()
    (out / "teacher_prefix.json").write_text("{}")  # left over from an older conversion
    convert(str(tmp_path / "train-00000.parquet"), str(out))
    (episode,) = read_episodes(out)
    student = ContextBuilder(ContextConfig()).build(episode.instruction, episode.messages[:2])
    assert TASK in student[1]["content"] and "environment_context" not in student[1]["content"]
    teacher = TeacherContext.load(out / "teacher_prefix.json").messages("open the drawer", [])
    assert [m["content"] for m in teacher[-2:]] == [ENVIRONMENT, TASK_MESSAGE.replace(TASK, "open the drawer")]


def test_only_environment_context_is_rejected():
    row = _row()
    row["messages"] = json.dumps([m for m in json.loads(row["messages"]) if m["content"] != TASK_MESSAGE])
    with pytest.raises(ConversionError, match="before the task message"):
        convert_row(row)


def test_extract_instruction():
    assert extract_instruction(TASK_MESSAGE) == TASK
    assert extract_instruction("blah complete this task:\npick up x") == "pick up x"
    assert extract_instruction("pick up x") == "pick up x"


def test_dataset_episodes_give_scoring_targets(tiny_model_path):
    """Step 0 scores Neso-18K turns with the teacher: each assistant turn becomes a target text."""
    from rua_vlm.config import ContextConfig
    from rua_vlm.context import ContextBuilder
    from rua_vlm.data.samples import dataset_rollout_samples, rollout_samples
    from rua_vlm.render import PromptRenderer
    from rua_vlm.tools import get_tools

    episode, _ = convert_row(_row())
    builder = ContextBuilder(ContextConfig())
    assert rollout_samples(episode, builder) == []  # no sampled text in dataset turns
    samples = dataset_rollout_samples(episode, builder, PromptRenderer(tiny_model_path), get_tools("compact"))
    assert [s.turn for s in samples] == [0, 2, 4]
    assert all(s.target_text.endswith("<|im_end|>") for s in samples)
