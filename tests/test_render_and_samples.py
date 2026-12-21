import numpy as np

from rua_vlm.config import ContextConfig
from rua_vlm.context import ContextBuilder
from rua_vlm.data.samples import Sample, compact_images, read_samples, sft_samples, write_samples
from rua_vlm.episodes import Episode
from rua_vlm.render import PromptRenderer, image_list
from rua_vlm.tools import compact_tools
from tests.test_context import _body


def test_render_and_split_target(tiny_model_path):
    r = PromptRenderer(tiny_model_path)
    builder = ContextBuilder(ContextConfig())
    prompt, target, _ = builder.samples("pick up the bowl", _body(2))[-1]
    head, tail = r.split_target(prompt, target, compact_tools())
    assert head.endswith("<|im_start|>assistant\n<think>")
    assert tail.endswith("<|im_end|>") and "<function=move_by>" in tail and "r2" in tail
    assert head.count("<|image_pad|>") == len(image_list(prompt, list(range(100))))


def test_compact_images_renumbers():
    prompt = [{"role": "tool", "content": [{"type": "image", "index": 7}, {"type": "image", "index": 3}]}]
    out, imgs = compact_images(prompt, [bytes([i]) for i in range(10)])
    assert [p["index"] for p in out[0]["content"]] == [0, 1] and imgs == [bytes([7]), bytes([3])]


def test_sample_shards_roundtrip_with_teacher(tmp_path):
    ep = Episode("e", _body(3), [bytes([i]) for i in range(8)], {"instruction": "t", "success": True})
    samples = sft_samples(ep, ContextBuilder(ContextConfig()))
    samples[0].teacher = {"target_ids": np.arange(3), "topk_ids": np.ones((3, 4), int),
                          "topk_logps": np.full((3, 4), -1.0), "token_logps": np.zeros(3)}
    n = write_samples(samples, str(tmp_path), shard_size=2, seed=0, buckets=2)
    back = {s.key: s for s in read_samples(str(tmp_path), shuffle_buffer=3)}
    assert n == len(samples) == len(back)
    s0 = back[samples[0].key]
    assert s0.teacher["topk_ids"].shape == (3, 4) and s0.prompt == samples[0].prompt
    assert isinstance(next(iter(back.values())), Sample)


def test_collate_left_pads_mm_token_type_ids():
    __import__("pytest").importorskip("torch")
    from rua_vlm.train.collate import Encoded, collate

    a = Encoded("a", [5, 6, 7], [-100, 6, 7], 1, {}, mm_token_type_ids=[0, 1, 0])
    b = Encoded("b", [8, 9], [-100, 9], 1, {}, mm_token_type_ids=[1, 0])
    out, _ = collate([a, b], pad_id=0)
    assert out["mm_token_type_ids"].tolist() == [[0, 1, 0], [0, 1, 0]]
    assert out["input_ids"].tolist() == [[5, 6, 7], [0, 8, 9]]
