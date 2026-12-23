"""Fast-RUA's real agent loop and sandbox, with a one-line robot instead of the simulator."""

import base64
import json
import threading
from pathlib import Path

import httpx
import numpy as np
import pytest

try:
    from rua_vlm.robot import harness
except ImportError as exc:
    pytest.skip(str(exc), allow_module_level=True)

from rua_harness.runtime.session import Session
from rua_harness.vision.sam3_client import Sam3Client

from rua_vlm.config import PlayConfig
from rua_vlm.generate import Generation, PromptRefused, Sampling, ScriptGenerator
from rua_vlm.render import PromptRenderer
from rua_vlm.robot import gateway as gateway_module
from rua_vlm.robot.fake_sam3 import make_server
from rua_vlm.robot.gateway import RecordingGateway
from rua_vlm.robot.play import InfrastructureError, check_sam3, play_session, to_episode
from tests.helpers import python_call


class ToySession(Session):
    """Solved once the hand has been sent past x = 0.5."""

    bench = "libero"
    proxy = "rua_harness.benches.libero.proxy"
    step_limit = 220
    instruction = "pick up the black bowl"

    def __init__(self):
        super().__init__({"task_name": "toy", "eval_seed": 0})
        self.step, self.solved = 0, False

    step = 0

    def open(self, settings, rec, attach):
        self.attach = attach

    def dispatch(self, name, args, kwargs):
        if name == "goto":
            self.step += 10
            self.solved = self.solved or args[0][0] > 0.5
        elif name == "look":
            self.attach("agentview", np.full((64, 64, 3), 90 + self.step, np.uint8), "agentview now")

    @property
    def over(self):
        return self.solved

    @property
    def verdict(self):
        return {"success": self.solved, "step": self.step, "step_limit": self.step_limit}

    def conclude(self, timeout_s):
        return self.verdict

    def card(self, settings):
        return "Instruction: pick up the black bowl\n", {}

    def start_pictures(self):
        return [("agentview", np.zeros((64, 64, 3), np.uint8)), ("wrist", np.full((64, 64, 3), 255, np.uint8))]

    def over_text(self):
        return "The episode is over."


class Replies:
    """A generator that gives these replies in turn, or raises them."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.prompts = []

    def generate(self, text, images, sampling):
        self.prompts.append((text, images, sampling))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return Generation(text=reply, prompt_tokens=len(text), completion_tokens=5, finish_reason="stop")


def _play(generator, tiny_model_path, tmp_path, give_up_after=None):
    gw = RecordingGateway(generator, PromptRenderer(tiny_model_path), Sampling(seed=7), give_up_after)
    run = play_session(ToySession(), gw, PlayConfig(sam3_url=""), tmp_path)
    return to_episode("toy", run.rec.dir, gw), gw


def test_an_episode_records_what_the_model_saw_and_wrote(tiny_model_path, tmp_path):
    replies = [python_call("robot.look()"), "Broken." + python_call("undefined_name"),
               python_call("robot.goto((0.6, 0, 0.1))")]
    generator = Replies(*replies)
    e, _ = _play(generator, tiny_model_path, tmp_path)
    assert e.success and e.meta["end"] == "episode_over"
    assert [t.reply for t in e.turns] == replies
    assert [t.prompt for t in e.turns] == [p for p, _, _ in generator.prompts]
    assert [e.turn_images(t) for t in e.turns] == [i for _, i, _ in generator.prompts]
    assert [len(t.images) for t in e.turns] == [2, 3, 3] and len(e.images) == 3
    assert e.turns[0].error is None and "NameError" in e.turns[1].error and e.turns[2].error is None
    assert e.turns[2].code == "robot.goto((0.6, 0, 0.1))"
    # the failed script and its error are in the next prompt, and thinking is off
    assert "undefined_name" in e.turns[2].prompt and "NameError" in e.turns[2].prompt
    assert e.turns[0].prompt.endswith("<think>\n\n</think>\n\n")
    seeds = [s.seed for _, _, s in generator.prompts]
    assert len(set(seeds)) == 3


def test_an_attempt_ends_when_every_script_fails(tiny_model_path, tmp_path):
    bad, good = python_call("undefined_name"), python_call("robot.look()")
    e, _ = _play(Replies(bad, good, bad, python_call("robot.look(")), tiny_model_path, tmp_path, give_up_after=2)
    assert not e.success and e.meta["end"] == "gave_up" and len(e.turns) == 4


def test_a_cut_off_script_moves_nothing(tiny_model_path, tmp_path):
    cut = python_call("robot.goto((0.6, 0, 0.1))").split("</parameter>")[0]
    finish = "<tool_call>\n<function=finish>\n<parameter=status>\nstuck\n</parameter>\n</function>\n</tool_call>"
    e, _ = _play(Replies(cut, finish), tiny_model_path, tmp_path)
    assert not e.success and e.meta["steps"] == 0 and e.meta["end"] == "finish"
    assert "cut off" in e.turns[0].error and e.turns[1].calls == ["finish"]


def test_a_dead_model_server_is_not_a_failed_attempt(tiny_model_path, tmp_path, monkeypatch):
    monkeypatch.setattr(gateway_module, "RETRY_WAITS_S", (0, 0))
    with pytest.raises(InfrastructureError):
        _play(Replies(*[ConnectionError("down")] * 3), tiny_model_path, tmp_path)
    # one hiccup is retried and leaves no trace in the episode
    e, gw = _play(Replies(ConnectionError("blip"), python_call("robot.goto((0.6, 0, 0.1))")), tiny_model_path, tmp_path)
    assert e.success and len(e.turns) == 1


def test_a_prompt_too_long_for_the_model_is_a_failed_attempt(tiny_model_path, tmp_path):
    e, _ = _play(Replies(python_call("robot.look()"), PromptRefused("too long")), tiny_model_path, tmp_path)
    assert not e.success and e.meta["end"] == "prompt_too_long" and len(e.turns) == 1


def test_script_generator(tiny_model_path, tmp_path):
    path = tmp_path / "cells.py"
    path.write_text("# %% look\nrobot.look()\n# %%\nfor x in (0.4, 0.6):\n    robot.goto((x, 0, 0.1))\n")
    e, _ = _play(ScriptGenerator(str(path)), tiny_model_path, tmp_path / "out")
    assert e.success and [t.code for t in e.turns][1].startswith("for x in")


def test_prompts_render_with_a_real_qwen_template(tiny_model_path, tmp_path):
    """The checkpoint's own template can't be downloaded in tests; this is the variant in Fast-RUA's repo."""
    path = harness.HARNESS.parent / "examples/models/qwen3_8_27b/train/chat_template_libero_gso_direct_tool.jinja"
    gw = RecordingGateway(Replies(python_call("robot.look()"), python_call("robot.goto((0.6, 0, 0.1))")),
                          PromptRenderer(tiny_model_path), Sampling())
    gw.renderer.tokenizer.chat_template = Path(path).read_text()
    play_session(ToySession(), gw, PlayConfig(sam3_url=""), tmp_path)
    last = gw.turns[-1].prompt
    assert last.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    assert python_call("robot.look()") + "<|im_end|>" in last  # history reads exactly as it was written
    assert last.startswith(gw.turns[0].prompt)  # so the server's prefix cache is used


@pytest.fixture
def sam3():
    server = make_server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def test_the_stand_in_speaks_sam3s_protocol(sam3):
    picture = np.full((200, 200, 3), 120, np.uint8)
    picture[50:90, 50:100] = (10, 10, 10)
    picture[120:160, 20:80] = (20, 140, 40)
    client = Sam3Client(sam3)
    (black,), (green,) = client.segment(picture, text="black bowl"), client.segment(picture, text="green bowl")
    assert black.box == (50, 50, 99, 89) and black.area == 2000 and green.box == (20, 120, 79, 159)
    (clicked,) = client.segment(picture, points=[(60, 60)])
    assert clicked.area == 2000
    assert client.segment(picture, text="toaster") == []
    check_sam3(sam3)


def test_a_dead_sam3_is_noticed():
    with pytest.raises(InfrastructureError):
        check_sam3("http://127.0.0.1:9")


def test_the_sglang_request_carries_text_and_jpegs():
    from rua_vlm.generate import SGLangGenerator
    from tests.helpers import jpeg

    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        if len(sent) == 2:
            return httpx.Response(400, text="input is too long")
        return httpx.Response(200, json={"text": "ok", "meta_info": {"prompt_tokens": 9, "completion_tokens": 1,
                                                                    "finish_reason": {"type": "stop"}}})

    gen = SGLangGenerator("http://model")
    gen.client = httpx.Client(transport=httpx.MockTransport(handler))
    out = gen.generate("hello", [jpeg()], Sampling(seed=3))
    assert (out.text, out.finish_reason, out.prompt_tokens) == ("ok", "stop", 9)
    head, data = sent[0]["image_data"][0].split(",")
    assert head == "data:image/jpeg;base64" and base64.b64decode(data) == jpeg()
    assert sent[0]["text"] == "hello" and sent[0]["sampling_params"]["sampling_seed"] == 3
    with pytest.raises(PromptRefused):
        gen.generate("hello", [], Sampling())
