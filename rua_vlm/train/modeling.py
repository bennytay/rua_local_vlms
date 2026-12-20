"""Loading the student (Qwen3.5-2B VLM) and the teacher for HF-side work."""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

_DTYPES = {"bfloat16": "bfloat16", "bf16": "bfloat16", "float16": "float16", "fp16": "float16",
           "float32": "float32", "fp32": "float32"}


def torch_dtype(name: str):
    import torch

    return getattr(torch, _DTYPES[name])


def load_processor(path: str):
    from transformers import AutoProcessor

    return AutoProcessor.from_pretrained(path)


def load_student(path: str, *, dtype: str = "bfloat16", attn_implementation: str = "sdpa", device: str | None = None):
    """Model and processor. Training loads fp32 master weights (dtype="float32") and autocasts:
    with bf16 weights, updates at lr 1e-6 round away."""
    import torch
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch_dtype(dtype),
                                                        attn_implementation=attn_implementation)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return model.to(device), load_processor(path)


def freeze_vision(model) -> int:
    """Freeze the vision tower (and its merger); returns the number of frozen parameters."""
    frozen = 0
    for name, p in model.named_parameters():
        if ".visual." in f".{name}" or name.startswith(("visual.", "model.visual.")):
            p.requires_grad_(False)
            frozen += p.numel()
    log.info("froze %.1fM vision parameters", frozen / 1e6)
    return frozen


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def apply_lora(model, rank: int, alpha: int):
    """LoRA on the language model's attention and MLP projections (vision tower untouched)."""
    from peft import LoraConfig, get_peft_model

    targets = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
    model = get_peft_model(model, LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=targets))
    model.print_trainable_parameters()
    return model


def mergeable(model):
    """The model to save: LoRA adapters merged in, so every downstream tool loads a plain checkpoint."""
    return model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
