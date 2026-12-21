"""Preflight for the training path on CPU: the real processor, the real samples, one batch, one
forward pass and loss of the real student. Catches missing packages (e.g. torchvision for Qwen3.5's
processor) and encoding/collate bugs before an A100 is paid for. Usage: preflight_train.py SAMPLES."""

import sys
import time

import torch

from rua_vlm.config import load_config
from rua_vlm.render import PromptRenderer
from rua_vlm.tools import get_tools
from rua_vlm.train.data import SampleEncoder, make_loader
from rua_vlm.train.modeling import freeze_vision, load_student
from rua_vlm.train.trainer import sft_loss

cfg = load_config("configs/modal.yaml")
model, processor = load_student(cfg.model.student, dtype="bfloat16", device="cpu",
                                attn_implementation=cfg.model.attn_implementation)
freeze_vision(model)
renderer = PromptRenderer(cfg.model.student, enable_thinking=cfg.model.enable_thinking)
encoder = SampleEncoder(processor, renderer, get_tools(cfg.context.tools), max_seq_len=cfg.sft.max_seq_len)
loader = make_loader(sys.argv[1], encoder, batch_size=1, pad_id=processor.tokenizer.pad_token_id, num_workers=0)
inputs, meta = next(iter(loader))
print("batch:", {k: tuple(v.shape) for k, v in inputs.items()}, "target tokens:", meta["target_lens"])
t0 = time.time()
with torch.no_grad():
    loss, stats = sft_loss(model, inputs, meta)
print(f"forward ok in {time.time() - t0:.0f} s on CPU:", stats)
assert torch.isfinite(loss), "loss is not finite"
