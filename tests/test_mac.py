"""The Mac's code (MLX) on its CPU build, which also runs on Linux: tiny random models against transformers' own."""

from __future__ import annotations

import threading

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
torch = pytest.importorskip("torch")
pytest.importorskip("mlx_vlm")

SIDE = 224


@pytest.fixture(scope="module")
def sam():
    """(our engine, transformers' detector, transformers' click model), with the same random weights."""
    from mlx_vlm.models.sam3 import Model, ModelConfig
    from mlx_vlm.models.sam3.processing_sam3 import Sam3Processor
    from transformers import Sam3TrackerConfig, Sam3TrackerModel, Sam3VideoConfig, Sam3VideoModel

    from rua_vlm.robot.sam3_mac import Engine

    torch.manual_seed(0)
    trunk = {"model_type": "sam3_vit_model", "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2,
             "num_attention_heads": 2, "image_size": SIDE, "patch_size": 14, "window_size": 8, "global_attn_indexes": [1],
             "pretrain_image_size": 112}
    vision = {"model_type": "sam3_vision_model", "backbone_config": trunk, "fpn_hidden_size": 32,
              "backbone_feature_sizes": [[64, 64], [32, 32], [16, 16]]}
    small = {"hidden_size": 32, "num_attention_heads": 2, "intermediate_size": 256}
    words = {**small, "num_hidden_layers": 1, "vocab_size": 100, "max_position_embeddings": 32, "projection_dim": 32,
             "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0}
    clicks = {"image_size": SIDE, "vision_config": vision,
              "prompt_encoder_config": {"hidden_size": 32, "image_size": SIDE, "patch_size": 14},
              "mask_decoder_config": {"hidden_size": 32, "mlp_dim": 64, "num_attention_heads": 2, "iou_head_hidden_dim": 32}}
    config = Sam3VideoConfig(detector_config={
        "vision_config": vision, "text_config": words, "geometry_encoder_config": {**small, "num_layers": 1},
        "detr_encoder_config": {**small, "num_layers": 1}, "detr_decoder_config": {**small, "num_layers": 2, "num_queries": 10},
        "mask_decoder_config": {"hidden_size": 32, "num_attention_heads": 2}}, tracker_config=clicks, low_res_mask_size=64)
    theirs = Sam3VideoModel(config).eval()
    weights = theirs.state_dict()

    tracker = Sam3TrackerModel(Sam3TrackerConfig(**clicks)).eval()
    renamed = {k.replace("tracker_model.", "").replace("tracker_neck.", "vision_encoder.neck.")
               .replace("detector_model.vision_encoder.backbone.", "vision_encoder.backbone."): v
               for k, v in weights.items() if not k.startswith("detector_model.vision_encoder.neck.")}
    assert not tracker.load_state_dict(renamed, strict=False).missing_keys

    ours = Model(ModelConfig.from_dict(config.to_dict()))
    converted = Model.sanitize({k: mx.array(v.numpy()) for k, v in weights.items() if "memory" not in k or "no_memory_e" in k})
    ours.load_weights(list(converted.items()), strict=False)
    processor = Sam3Processor(image_size=SIDE)
    ids = np.array([[1, 7, 8, 2] + [0] * 28])
    processor.preprocess_text = lambda text: {"input_ids": ids, "attention_mask": (ids > 0).astype(np.int64)}
    return Engine(ours, processor, dtype=mx.float32), theirs.detector_model, tracker


def full_size(logits, h, w):
    return (torch.nn.functional.interpolate(logits[None], (h, w), mode="bilinear", align_corners=False)[0] > 0).numpy()


def same(ours, masks, scores):
    assert len(ours) == len(masks)
    np.testing.assert_allclose([s for _, s in ours], scores, atol=2e-3)
    for (mask, _), expected in zip(ours, masks):
        assert mask.any() and not mask.all() and (mask != expected).mean() < 0.005


def test_sam3_on_the_mac_answers_like_the_reference(sam):
    engine, detector, tracker = sam
    rgb = np.random.default_rng(0).integers(0, 255, (120, 200, 3), np.uint8).repeat(2, 0).repeat(2, 1)
    h, w = rgb.shape[:2]
    picture = engine.encode(rgb)
    pixels = torch.tensor(engine.processor.preprocess_image(rgb)["pixel_values"]).permute(0, 3, 1, 2)
    words = engine.processor.preprocess_text("bowl")
    with torch.no_grad():
        out = detector(pixel_values=pixels, input_ids=torch.tensor(words["input_ids"]),
                       attention_mask=torch.tensor(words["attention_mask"]))
        scores = (out.pred_logits.sigmoid() * out.presence_logits.sigmoid())[0]
        best = scores.argsort(descending=True)[:3]
        same(engine.by_text(picture, "bowl", 3, 0.0), full_size(out.pred_masks[0, best], h, w), scores[best])

        x, y = SIDE / w, SIDE / h
        for points, labels, box, many in (([[130, 90]], [1], None, True), ([[130, 90], [20, 200]], [1, 0], None, False),
                                          (None, None, [50, 40, 300, 200], False), ([[60, 60]], [0], [50, 40, 300, 200], False)):
            out = tracker(pixel_values=pixels, multimask_output=many,
                          input_points=torch.tensor([[[[a * x, b * y] for a, b in points]]]) if points else None,
                          input_labels=torch.tensor([[labels]]) if points else None,
                          input_boxes=torch.tensor([[[box[0] * x, box[1] * y, box[2] * x, box[3] * y]]]) if box else None)
            order = out.iou_scores[0, 0].argsort(descending=True)
            same(engine.by_prompt(picture, points, labels, box, many), full_size(out.pred_masks[0, 0, order], h, w),
                 out.iou_scores[0, 0, order])


def test_the_harness_can_talk_to_it(sam):
    from rua_vlm.robot.sam3_http import Server

    from rua_harness.vision.sam3_client import Sam3Client, Sam3Error  # isort: skip

    server = Server(lambda: sam[0], keep=1)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    client = Sam3Client(f"http://127.0.0.1:{server.server_address[1]}")
    first, second = np.random.default_rng(1).integers(0, 255, (2, 100, 160, 3), np.uint8)
    assert client.available() and client.segment(first, text="bowl", max_masks=2)[0].mask.shape == (100, 160)
    assert len(client.segment(second, points=[(50, 40)])) <= 3
    client.segment(first, box=(10, 10, 90, 80))  # it was dropped for the second picture, and is sent again
    assert client.stats["reuploads"] == 1
    with pytest.raises(Sam3Error, match="outside the 160x100 picture"):
        client.segment(first, points=[(150, 120)])
    server.shutdown()


@pytest.fixture(scope="module")
def make_2b():
    """Makes generators that share one tiny Qwen3.5 with random weights."""
    from mlx_vlm.models.qwen3_5 import Model, ModelConfig
    from transformers import AutoTokenizer

    from rua_vlm.generate_mlx import MLXGenerator
    from tests.conftest import TINY

    tokenizer = AutoTokenizer.from_pretrained(TINY)
    pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    text = {"model_type": "qwen3_5_text", "hidden_size": 32, "intermediate_size": 64, "linear_num_value_heads": 2,
            "linear_num_key_heads": 2, "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4,
            "num_hidden_layers": 4, "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16, "rms_norm_eps": 1e-6,
            "vocab_size": len(tokenizer), "max_position_embeddings": 4096,
            "rope_parameters": {"type": "default", "mrope_section": [1, 1, 0], "rope_theta": 10000, "partial_rotary_factor": 0.25}}
    vision = {"model_type": "qwen3_5", "depth": 1, "hidden_size": 32, "intermediate_size": 64, "out_hidden_size": 32,
              "num_heads": 2, "patch_size": 4, "spatial_merge_size": 2, "temporal_patch_size": 2, "num_position_embeddings": 16,
              "deepstack_visual_indexes": []}
    mx.random.seed(0)
    model = Model(ModelConfig.from_dict({
        "model_type": "qwen3_5", "text_config": text, "vision_config": vision, "image_token_id": pad,
        "vision_start_token_id": tokenizer.convert_tokens_to_ids("<|vision_start|>"), "vocab_size": len(tokenizer)}))
    # random recurrent weights make small numbers; let the words differ
    model.language_model.model.embed_tokens.weight = mx.random.normal((len(tokenizer), 32))
    mx.eval(model.parameters())

    class Processor:
        def __init__(self):
            self.tokenizer = tokenizer

        def __call__(self, text, images=None, return_tensors="np"):
            ids = tokenizer(text[0].replace("<|image_pad|>", "<|image_pad|>" * 4), add_special_tokens=False)["input_ids"]
            shades = [np.asarray(i).mean() / 255 for i in images or []]
            return {"input_ids": np.array([ids]), "image_grid_thw": np.array([[1, 4, 4]] * len(shades)),
                    "pixel_values": np.repeat(np.array(shades, np.float32), 16)[:, None] * np.ones((1, 96), np.float32)}

    def make():
        gen = MLXGenerator.__new__(MLXGenerator)
        gen._start(lambda: (model, Processor()))
        return gen

    return make


def test_the_2b_answers_the_same_with_and_without_its_memory(make_2b, monkeypatch):
    from rua_vlm import generate_mlx
    from rua_vlm.generate import Sampling
    from tests.helpers import jpeg

    monkeypatch.setattr(generate_mlx, "CHUNK", 16)
    fixed = "<|im_start|>system\n" + "You move a robot arm with short scripts. " * 5 + "<|im_end|>\n<|im_start|>user\n"
    picture = "<|vision_start|><|image_pad|><|vision_end|>"
    kept, greedy = make_2b(), Sampling(temperature=0, max_new_tokens=6)
    known = kept.preread(fixed)
    assert known > 20

    def step(text, shades):
        """Tokens read by the generator that remembers, after checking it against one that doesn't."""
        def scores(gen):
            read, _, count, unread = gen._read(text, [jpeg(s) for s in shades])
            return np.array(read.astype(mx.float32)), count - unread

        (with_memory, remembered), (without, none) = (gen._run(scores, gen) for gen in (kept, make_2b()))
        np.testing.assert_allclose(with_memory, without, atol=1e-3)
        assert none == 0 and np.ptp(without) > 0.1
        return remembered

    first = fixed + f"pick up the bowl {picture}<|im_end|>\n<|im_start|>assistant\n"
    assert step(first, [10]) == known
    reply = kept.generate(first, [jpeg(10)], greedy)
    assert reply.completion_tokens == 6 and reply.finish_reason == "length"
    assert reply.text == make_2b().generate(first, [jpeg(10)], greedy).text

    second = first + reply.text + f"<|im_end|>\n<|im_start|>user\n{picture}<|im_end|>\n<|im_start|>assistant\n"
    prompt_end = len(kept.tokenizer.encode(first, add_special_tokens=False)) + 3  # a picture is 4 tokens here
    assert step(second, [10, 90]) >= prompt_end
    third = second + f"go on<|im_end|>\n<|im_start|>user\n{picture}<|im_end|>\n<|im_start|>assistant\n"
    assert step(third, [10, 90, 200]) > prompt_end
    # the harness drops an old picture; a new run has the same words and other pictures; a run without pictures
    assert step(third.replace(picture, "[dropped]", 2).replace("[dropped]", picture, 1), [10, 200]) == prompt_end
    assert step(first, [60]) == known
    assert step(fixed + "stop<|im_end|>\n<|im_start|>assistant\n", []) == known
    assert step("something else entirely", []) == 0


def test_a_failed_reply_does_not_spoil_the_next(make_2b):
    from rua_vlm.generate import Sampling
    from tests.helpers import jpeg

    gen, greedy = make_2b(), Sampling(temperature=0, max_new_tokens=3)
    prompt = "look <|vision_start|><|image_pad|><|vision_end|> and say"
    before = gen.generate(prompt, [jpeg(9)], greedy).text
    with pytest.raises(Exception):  # noqa: B017, PT011 - PIL's
        gen.generate(prompt + before + " more", [b"not a picture"], greedy)
    assert gen.generate(prompt, [jpeg(9)], greedy).text == before
