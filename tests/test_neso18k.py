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


# Every wording found in 96 Neso-18K rows.
WORDINGS = [
    "You are assigned this robot task:\n{T}\n\nUse the tools provided by the configured MCP server `robot` to access and control the robot and complete this task.",
    "The configured `robot` MCP server gives you access to the robot and its control tools. Use these tools to carry out the task below:\n{T}",
    "The configured MCP server `robot` provides tools for accessing and controlling the robot. Use those tools to complete the following task:\n{T}",
    "Goal:\n{T}\n\nUse the configured MCP server `robot` to access and control the robot and achieve this goal.",
    "Your goal is:\n{T}\n\nAccess the robot through the configured `robot` MCP server and use its tools to control the robot and accomplish this goal.",
    "Objective:\n{T}\n\nConnect to the configured MCP server `robot` and use its robot-control tools to achieve this objective.",
    "Task objective:\n{T}\n\nAccess the robot through the configured MCP server `robot`, then use its tools to control the robot and reach this objective.",
    "Connect to the configured MCP server `robot` and use its tools to control the robot and complete this task:\n{T}",
    "Connect to the configured `robot` MCP server. Use its tools to control the robot and carry out this task:\n{T}",
    "Please complete this task by connecting to the configured MCP server `robot` and controlling the robot through its tools:\n{T}",
    "Carry out the following instruction by accessing the configured `robot` MCP server and using its tools to control the robot:\n{T}",
    "Access the robot in the current environment through the configured MCP server `robot`. Use its tools to control the robot and accomplish this task:\n{T}",
    "Control the robot through the tools exposed by the configured MCP server `robot` to complete the following task:\n{T}",
    "Task to complete: {T}\nAccess and control the robot using the tools of the configured `robot` MCP server.",
    "Robot task: {T}\nConnect to the configured MCP server `robot` and use its tools to control the robot and complete the task.",
    "Task: {T}\nConnect to the configured `robot` MCP server and control the robot through its tools to complete this task.",
    "For this robot task:\n{T}\n\nAccess the configured MCP server `robot` and use the tools it provides to control the robot and complete the task.",
    "## Task\n{T}\n\n## Robot access\nUse the configured MCP server `robot` to access the robot, then control it with the server's tools to complete the task above.",
    "{T}\n\nConnect to the configured `robot` MCP server and use its tools to control the robot until the task is complete.",
    "{T}\n\nComplete this task by controlling the robot with the tools provided by the configured `robot` MCP server.",
]


@pytest.mark.parametrize("wording", WORDINGS)
@pytest.mark.parametrize("task", [TASK, "Pick up the black bowl originally on the stove.",
                                  "Place the black bowl you are holding on the plate."])
def test_extract_instruction(wording, task):
    assert extract_instruction(wording.replace("{T}", task)) == task


@pytest.mark.parametrize("text", ["Goal:\n", "pick up x\nthen dance", "Use `robot`."])
def test_unclear_task_is_rejected(text):
    with pytest.raises(ConversionError, match="cannot find the task"):
        extract_instruction(text)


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
