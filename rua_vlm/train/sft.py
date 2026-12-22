"""Supervised fine-tuning of the student on sample shards (Neso-18K)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from ..config import StudyConfig, to_dict
from ..data.samples import count_samples
from ..render import PromptRenderer
from ..tools import get_tools
from .collate import SampleEncoder
from .data import make_loader, steps_for
from .modeling import apply_lora, count_trainable, freeze_vision, load_student
from .trainer import LoopConfig, Trainer, sft_loss

log = logging.getLogger(__name__)


def run_sft(cfg: StudyConfig, samples: str | list[str], *, init: str | None = None, output: str | None = None,
            max_steps: int | None = None, num_workers: int = 4) -> Path:
    """Train from `init` (default: the base student) on `samples`; returns the final checkpoint dir."""
    s = cfg.sft
    output = Path(output or s.output)
    model, processor = load_student(init or cfg.model.student, dtype="bfloat16" if s.lora_rank else "float32",
                                    attn_implementation=cfg.model.attn_implementation)
    if s.freeze_vision:
        freeze_vision(model)
    if s.lora_rank:
        model = apply_lora(model, s.lora_rank, s.lora_alpha)
    if s.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    log.info("trainable parameters: %.1fM", count_trainable(model) / 1e6)

    renderer = PromptRenderer(init or cfg.model.student, enable_thinking=cfg.model.enable_thinking)
    encoder = SampleEncoder(processor, renderer, get_tools(cfg.context.tools), max_seq_len=s.max_seq_len)
    n = count_samples(samples)
    steps = max_steps or steps_for(n, s.batch_size, s.grad_accum, s.epochs)
    log.info("%d samples, %d optimizer steps", n, steps)
    loop = LoopConfig(lr=s.lr, warmup_ratio=s.warmup_ratio, weight_decay=s.weight_decay, grad_accum=s.grad_accum,
                      total_steps=steps, save_every=s.save_every, seed=s.seed)
    output.mkdir(parents=True, exist_ok=True)
    (output / "study_config.json").write_text(json.dumps(to_dict(cfg), indent=2))
    trainer = Trainer(model, processor, sft_loss, loop, output)
    loader = make_loader(samples, encoder, batch_size=s.batch_size, pad_id=processor.tokenizer.pad_token_id,
                         num_workers=num_workers, seed=s.seed, epochs=s.epochs,
                         skip=trainer.samples_seen, max_skipped_fraction=s.max_skipped_fraction)
    trainer.fit(loader)
    log.info("%s", loader.dataset.skip_report())
    return output / "final"
