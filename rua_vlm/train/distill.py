"""Semi-OPD training step: several epochs over one round's teacher-scored student rollouts.

A round is (rua rollout -> rua teacher score -> rua distill). `rua semi-opd` chains rounds; this
module is the training part. The loss is the clipped top-k forward KL by default; the reverse-KL
OPD loss is available for the optional ablation.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import torch

from ..config import StudyConfig, to_dict
from ..data.samples import count_samples
from ..render import PromptRenderer
from ..tools import get_tools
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
    renderer = PromptRenderer(init, enable_thinking=cfg.model.enable_thinking)
    encoder = SampleEncoder(processor, renderer, get_tools(cfg.context.tools), max_seq_len=d.max_seq_len)
    n = count_samples(scored)
    steps = max_steps or steps_for(n, d.batch_size, d.grad_accum, d.epochs_per_round)
    loop = LoopConfig(lr=d.lr, warmup_ratio=0.05, grad_accum=d.grad_accum, total_steps=steps, seed=d.seed)
    out.mkdir(parents=True, exist_ok=True)
    (out / "study_config.json").write_text(json.dumps(to_dict(cfg), indent=2))
    loss = make_distill_loss(d.loss, clip=d.clip, renormalize=d.renormalize_teacher)
    trainer = Trainer(model, processor, loss, loop, out)
    loader = make_loader(scored, encoder, batch_size=d.batch_size, pad_id=processor.tokenizer.pad_token_id,
                         num_workers=num_workers, seed=d.seed, epochs=d.epochs_per_round,
                         skip=trainer.samples_seen)
    trainer.fit(loader)
    log.info("dropped %d misaligned and %d over-length samples", encoder.misaligned, encoder.skipped)
    return out / "final"


def measure_overlap(cfg: StudyConfig, scored: str, *, model_path: str, limit: int = 2000) -> dict:
    """Step 3's overlap check: mean teacher/student top-k overlap on scored student turns."""
    from ..data.samples import read_samples
    from .collate import collate

    model, processor = load_student(model_path, dtype=cfg.model.dtype)
    model.eval()
    renderer = PromptRenderer(model_path, enable_thinking=cfg.model.enable_thinking)
    encoder = SampleEncoder(processor, renderer, get_tools(cfg.context.tools), max_seq_len=cfg.distill.max_seq_len)
    totals, n_tokens, n = {"overlap": 0.0, "kl": 0.0}, 0, 0
    for sample in read_samples(scored):
        if n >= limit:
            break
        enc = encoder.encode(sample)
        if enc is None:
            continue
        inputs, meta = collate([enc], processor.tokenizer.pad_token_id)
        device = next(model.parameters()).device
        with torch.no_grad():
            logits = model(**{k: v.to(device) for k, v in inputs.items()}, logits_to_keep=meta["target_lens"][0] + 1).logits
        rows = target_positions(logits, meta["target_lens"])
        mask = torch.ones(rows.shape[0], device=device)
        t = rows.shape[0]
        _, stats = forward_kl_topk(rows, meta["topk_ids"].to(device), meta["topk_logps"].to(device), mask,
                                   clip=cfg.distill.clip, renormalize=cfg.distill.renormalize_teacher)
        totals["overlap"] += topk_overlap(rows, meta["topk_ids"].to(device), mask) * t
        totals["kl"] += stats["kl"] * t
        n_tokens += t
        n += 1
    return {"samples": n, "tokens": n_tokens, **{k: v / max(1, n_tokens) for k, v in totals.items()},
            "misaligned": encoder.misaligned}
