"""A small single-GPU training loop shared by SFT, DAgger and Semi-OPD.

fp32 master weights with bf16 autocast, AdamW, linear warmup + cosine decay, gradient
accumulation and clipping, JSONL logs, and checkpoints that load straight into SGLang, MLX
conversion or `transformers`. A 2B model trained this way needs ~35 GB, so one A100 80GB.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import torch

log = logging.getLogger(__name__)


@dataclass
class LoopConfig:
    lr: float = 1e-5
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    grad_accum: int = 4
    max_grad_norm: float = 1.0
    total_steps: int = 1000  # optimizer steps
    log_every: int = 10
    eval_every: int = 0
    save_every: int = 0
    seed: int = 0


def cosine_lr(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return peak * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


LossFn = Callable[[torch.nn.Module, dict, dict], tuple[torch.Tensor, dict]]


class Trainer:
    def __init__(self, model, processor, loss_fn: LossFn, cfg: LoopConfig, output: str | Path, *,
                 eval_fn: Callable[[], dict] | None = None):
        self.model, self.processor, self.loss_fn, self.cfg = model, processor, loss_fn, cfg
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.eval_fn = eval_fn
        params = [p for p in model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay, betas=(0.9, 0.95),
                                           fused=torch.cuda.is_available())
        self.step = 0
        self.samples_seen = 0
        self._log = (self.output / "train_log.jsonl").open("a")
        self.device = next(model.parameters()).device

    def fit(self, batches: Iterable[tuple[dict, dict]]) -> None:
        cfg = self.cfg
        warmup = int(cfg.total_steps * cfg.warmup_ratio) if cfg.warmup_ratio < 1 else int(cfg.warmup_ratio)
        self.model.train()
        acc_stats: dict[str, float] = {}
        micro, t0, tokens = 0, time.perf_counter(), 0
        for inputs, meta in batches:
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                loss, stats = self.loss_fn(self.model, inputs, meta)
            (loss / cfg.grad_accum).backward()
            tokens += sum(meta["target_lens"])
            self.samples_seen += len(meta["target_lens"])
            for k, v in stats.items():
                acc_stats[k] = acc_stats.get(k, 0.0) + float(v) / cfg.grad_accum
            micro += 1
            if micro % cfg.grad_accum:
                continue
            lr = cosine_lr(self.step, cfg.total_steps, warmup, cfg.lr)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self.step += 1
            if self.step % cfg.log_every == 0:
                dt = time.perf_counter() - t0
                record = {"step": self.step, "time": time.time(), "samples_seen": self.samples_seen, "lr": lr, "grad_norm": float(norm), "target_tok_per_s": tokens / dt,
                          **{k: v / cfg.log_every for k, v in acc_stats.items()}}
                self._write(record)
                acc_stats, t0, tokens = {}, time.perf_counter(), 0
            if cfg.eval_every and self.eval_fn and self.step % cfg.eval_every == 0:
                self.model.eval()
                self._write({"step": self.step, **{f"eval/{k}": v for k, v in self.eval_fn().items()}})
                self.model.train()
            if cfg.save_every and self.step % cfg.save_every == 0:
                self.save(self.output / f"step-{self.step}")
            if self.step >= cfg.total_steps:
                break
        self.save(self.output / "final")

    def save(self, path: Path) -> None:
        from .modeling import mergeable

        path.mkdir(parents=True, exist_ok=True)
        model = self.model
        if hasattr(model, "merge_and_unload") and path.name == "final":
            model = mergeable(model)
        model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)
        (path / "trainer_state.json").write_text(json.dumps({"step": self.step}))
        log.info("saved %s", path)

    def _write(self, record: dict) -> None:
        log.info(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()))
        self._log.write(json.dumps(record) + "\n")
        self._log.flush()


def sft_loss(model, inputs: dict, meta: dict) -> tuple[torch.Tensor, dict]:
    """Cross-entropy on target tokens only, computing logits for the last positions only."""
    from .collate import target_ids, target_positions

    keep = max(meta["target_lens"]) + 1
    logits = model(**inputs, logits_to_keep=keep).logits
    rows = target_positions(logits, meta["target_lens"])
    labels = target_ids(meta["labels"], meta["target_lens"]).to(rows.device)
    loss = torch.nn.functional.cross_entropy(rows.float(), labels)
    with torch.no_grad():
        acc = (rows.argmax(-1) == labels).float().mean()
    return loss, {"loss": float(loss.detach()), "token_acc": float(acc)}
