from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TINY = str(ROOT / "tests" / "fixtures" / "tiny_qwen")
IMAGE_TOKENS = 4  # tokens each image expands to in the fake processor


@pytest.fixture
def tiny_model_path() -> str:
    return TINY


class FakeProcessor:
    """Mimics a Qwen-VL processor: expands each <|image_pad|> into IMAGE_TOKENS tokens."""

    def __init__(self, path: str = TINY):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.pad_id = self.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    def __call__(self, text, images=None, return_tensors="pt"):
        import torch

        (t,) = text
        n_images = t.count("<|image_pad|>")
        assert n_images == len(images or []), (n_images, len(images or []))
        t = t.replace("<|image_pad|>", "<|image_pad|>" * IMAGE_TOKENS)
        ids = self.tokenizer(t, add_special_tokens=False)["input_ids"]
        out = {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
        if images:
            out["pixel_values"] = torch.zeros(len(images) * IMAGE_TOKENS, 3)
            out["image_grid_thw"] = torch.tensor([[1, 2, 2]] * len(images))
        return out


@pytest.fixture
def fake_processor() -> FakeProcessor:
    pytest.importorskip("torch")
    return FakeProcessor()
