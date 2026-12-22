"""Semi-OPD training: a few epochs over the student's practice runs, scored by the teacher.

The steps are `rua practice`, `rua score`, then this (`rua train distill`). The loss
is the clipped top-k forward KL by default; `reverse_kl_sampled` is the usual OPD loss, for comparison.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch

from ..config import StudyConfig, to_dict
from ..data.samples import count_samples
from .collate import SampleEncoder, target_ids, target_positions
from .data import make_loader, steps_for
from .losses import forward_kl_topk, reverse_kl_sampled, topk_overlap
from .modeling import freeze_vision, load_student
from .trainer import LoopConfig, Trainer

log = logging.getLogger(__name__)


def make_distill_loss(kind: str, *, clip: float, renormalize: bool):
    def loss_fn(model, inputs: dict, meta: dict):
        keep = max(meta["target_lens"]) + 1
        logits = model(**inputs, logits_to_keep=keep).logits
        rows = target_positions(logits, meta["target_lens"])
        device = rows.device
        mask = torch.ones(rows.shape[0], device=device)
        if kind == "forward_kl_topk":
            loss, stats = forward_kl_topk(rows, meta["topk_ids"].to(device), meta["topk_logps"].to(device), mask,
                                          clip=clip, renormalize=renormalize)
        elif kind == "reverse_kl_sampled":
            sampled = target_ids(meta["labels"], meta["target_lens"]).to(device)
            loss, stats = reverse_kl_sampled(rows, sampled, meta["token_logps"].to(device), mask, clip=clip)
        else:
            raise ValueError(f"Unknown distillation loss {kind!r}")
        with torch.no_grad():
            stats["overlap_topk"] = topk_overlap(rows.detach(), meta["topk_ids"].to(device), mask)
        return loss, {"loss": float(loss.detach()), **stats}

    return loss_fn


def run_distill(cfg: StudyConfig, scored: str | list[str], *, init: str, output: str, max_steps: int | None = None,
                num_workers: int = 4) -> Path:
    d = cfg.distill
    out = Path(output)
    model, processor = load_student(init, dtype="float32", attn_implementation=cfg.model.attn_implementation)
    if cfg.sft.freeze_vision:
        freeze_vision(model)
    if cfg.sft.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.config.use_cache = False
    encoder = SampleEncoder(processor, max_seq_len=d.max_seq_len)
    n = count_samples(scored)
    steps = max_steps or steps_for(n, d.batch_size, d.grad_accum, d.epochs)
    loop = LoopConfig(lr=d.lr, warmup_ratio=0.05, grad_accum=d.grad_accum, total_steps=steps, seed=d.seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "study_config.json").write_text(json.dumps(to_dict(cfg), indent=2))
    loss = make_distill_loss(d.loss, clip=d.clip, renormalize=d.renormalize_teacher)
    trainer = Trainer(model, processor, loss, loop, out)
    loader = make_loader(scored, encoder, batch_size=d.batch_size, pad_id=processor.tokenizer.pad_token_id,
                         num_workers=num_workers, seed=d.seed, epochs=d.epochs,
                         skip=trainer.samples_seen, max_skipped_fraction=d.max_skipped_fraction)
    trainer.fit(loader)
    log.info("%s", loader.dataset.skip_report())
    return out / "final"
