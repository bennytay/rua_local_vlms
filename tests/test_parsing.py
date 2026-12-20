from rua_vlm.chat import bare_tool_name
from rua_vlm.parsing import parse_output


def test_xml_tool_call_with_open_think():
    text = ("I see the bowl on the left.\n</think>\n\n<tool_call>\n<function=move_to>\n<parameter=eef_position>\n"
            "[0.45, 0.02, 0.2]\n</parameter>\n</function>\n</tool_call>")
    out = parse_output(text)
    assert out.reasoning == "I see the bowl on the left."
    assert out.format == "xml" and not out.malformed
    assert out.tool_calls[0]["function"] == {"name": "move_to", "arguments": {"eef_position": [0.45, 0.02, 0.2]}}


def test_json_fallback_and_namespace():
    out = parse_output('<think>x</think><tool_call>{"name": "mcp__robot__set_gripper", "arguments": {"gripper": "open"}}</tool_call>')
    assert out.format == "json"
    assert out.tool_calls[0]["function"]["name"] == "set_gripper"


def test_malformed_and_plain_text():
    assert parse_output("<tool_call>{not json</tool_call>").malformed
    out = parse_output("The task is done.")
    assert out.tool_calls == [] and out.content == "The task is done."


def test_bare_tool_name():
    assert bare_tool_name("mcp__robot__move_to") == "move_to"
    assert bare_tool_name("robot.init") == "init"
    assert bare_tool_name("move_by") == "move_by"
