from rua_vlm.parsing import parse_reply
from tests.helpers import TOOLS, python_call


def test_a_script_comes_back_exactly_as_written():
    code = "if True:\n    print('hi')\n\n\nx = [1, 2]"
    out = parse_reply("I see it." + python_call(code), TOOLS)
    assert out.calls == [("python", {"code": code})]
    assert out.content == "I see it." and not out.errors


def test_code_that_looks_like_json_stays_text():
    for code in ("1", "[1, 2]", '"done"', "  indented"):
        assert parse_reply(python_call(code), TOOLS).calls == [("python", {"code": code})]


def test_a_cut_off_script_is_not_run():
    text = python_call("robot.goto((0.5, 0, 0.1))\nrobot.gripper('close')")
    out = parse_reply(text[: text.index("gripper")], TOOLS)
    assert out.calls == [] and out.errors == ["tool call 1 is cut off"]


def test_malformed_call_and_plain_text():
    assert parse_reply("<tool_call>{}</tool_call>", TOOLS).errors == ["tool call 1 is malformed"]
    out = parse_reply("The bowl is on the plate.", TOOLS)
    assert out.calls == [] and not out.errors and out.content == "The bowl is on the plate."


def test_thinking_is_split_off():
    out = parse_reply("<think>\nhm\n</think>\n\nok" + python_call("1"), TOOLS)
    assert out.reasoning == "hm" and out.content == "ok" and len(out.calls) == 1
