"""A small single-GPU training loop shared by SFT and Semi-OPD.

fp32 master weights with bf16 autocast, AdamW, linear warmup + cosine decay, gradient
accumulation and clipping, JSONL logs, and checkpoints that load straight into SGLang, MLX
conversion or `transformers`. A 2B model trained this way needs ~35 GB, so one A100 80GB.

Cloud GPUs can be preempted and runs have a time limit, so the loop also writes a resumable
`last/` checkpoint (weights, optimizer, step) every `checkpoint_minutes`. A new Trainer on the same
output directory picks it up and skips the batches already trained on (approximately: the skip is
counted in samples read, so a resumed run may see a few hundred samples twice or not at all).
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
    checkpoint_minutes: float = 30.0  # resumable last/ checkpoint; 0 = never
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
        self._last_checkpoint = time.monotonic()
        self.resumed = self._resume()

    @property
    def done(self) -> bool:
        return (self.output / "final" / "trainer_state.json").exists()

    def fit(self, batches: Iterable[tuple[dict, dict]]) -> None:
        cfg = self.cfg
        warmup = int(cfg.total_steps * cfg.warmup_ratio) if cfg.warmup_ratio < 1 else int(cfg.warmup_ratio)
        self.model.train()
        acc_stats: dict[str, float] = {}
        micro, t0, tokens, since_log = 0, time.perf_counter(), 0, 0
        if self.done:
            log.info("%s already finished", self.output / "final")
            return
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
            since_log += 1
            # The first and last steps too, so that even a very short run says how fast it went.
            if self.step % cfg.log_every == 0 or self.step in (1, cfg.total_steps):
                dt = time.perf_counter() - t0
                record = {"step": self.step, "time": time.time(), "samples_seen": self.samples_seen, "lr": lr, "grad_norm": float(norm), "target_tok_per_s": tokens / dt,
                          **{k: v / since_log for k, v in acc_stats.items()}}
                self._write(record)
                acc_stats, t0, tokens, since_log = {}, time.perf_counter(), 0, 0
            if cfg.eval_every and self.eval_fn and self.step % cfg.eval_every == 0:
                self.model.eval()
                self._write({"step": self.step, **{f"eval/{k}": v for k, v in self.eval_fn().items()}})
                self.model.train()
            if cfg.save_every and self.step % cfg.save_every == 0:
                self.save(self.output / f"step-{self.step}")
            if self.step >= cfg.total_steps:
                break
            if cfg.checkpoint_minutes and time.monotonic() - self._last_checkpoint > 60 * cfg.checkpoint_minutes:
                self.save_last()
        self.save(self.output / "final")
        self._drop_last()

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        model = self.model
        if path.name == "final":
            # Serving, MLX conversion and the next round all load bf16: half the bytes to store and move.
            # (Resumable fp32 state lives in last/, which is deleted once training finishes.)
            model = model.to(torch.bfloat16)
        model.save_pretrained(path, safe_serialization=True)
        self.processor.save_pretrained(path)
        (path / "trainer_state.json").write_text(json.dumps({"step": self.step}))
        log.info("saved %s", path)

    # --- resuming -------------------------------------------------------------------------

    def save_last(self) -> None:
        """A checkpoint that can't be written (a full disk, say) costs a line in the log, not the run."""
        import shutil

        self._last_checkpoint = time.monotonic()
        try:
            self._write_last()
        except (OSError, RuntimeError) as exc:  # torch.save raises RuntimeError when a write fails
            shutil.rmtree(self.output / "last.tmp", ignore_errors=True)
            log.warning("no resumable checkpoint at step %d (%.0f GB free): %s", self.step,
                        shutil.disk_usage(self.output).free / 1e9, exc)

    def _write_last(self) -> None:
        """Weights + optimizer + counters, written to a temp dir then renamed (never half-written)."""
        import shutil

        tmp, last = self.output / "last.tmp", self.output / "last"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        trainable = {n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad}
        torch.save({"params": trainable, "optimizer": self.optimizer.state_dict(), "step": self.step,
                    "samples_seen": self.samples_seen}, tmp / "state.pt")
        shutil.rmtree(last, ignore_errors=True)
        tmp.rename(last)
        log.info("resumable checkpoint at step %d", self.step)

    def _resume(self) -> bool:
        path = self.output / "last" / "state.pt"
        if not path.exists() or self.done:
            return False
        state = torch.load(path, map_location="cpu", weights_only=False)
        params = dict(self.model.named_parameters())
        with torch.no_grad():
            for name, value in state["params"].items():
                params[name].copy_(value.to(params[name].device))
        self.optimizer.load_state_dict(state["optimizer"])
        self.step, self.samples_seen = state["step"], state["samples_seen"]
        log.info("resumed from step %d (%d samples seen)", self.step, self.samples_seen)
        return True

    def _drop_last(self) -> None:
        import shutil

        shutil.rmtree(self.output / "last", ignore_errors=True)

    def _write(self, record: dict) -> None:
        log.info(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in record.items()))
        self._log.write(json.dumps(record) + "\n")
        self._log.flush()


def sft_loss(model, inputs: dict, meta: dict) -> tuple[torch.Tensor, dict]:
    """Cross-entropy on target tokens only."""
    from .collate import predict_targets

    rows, labels = predict_targets(model, inputs, meta["labels"])
    loss = torch.nn.functional.cross_entropy(rows.float(), labels)
    with torch.no_grad():
        acc = (rows.argmax(-1) == labels).float().mean()
    return loss, {"loss": float(loss.detach()), "token_acc": float(acc)}
