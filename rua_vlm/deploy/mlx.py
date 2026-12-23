"""Export a checkpoint to MLX (bf16, 8-bit, 4-bit) and time it on the Mac.

The timing replays real prompts from evaluation runs, one at a time as on the robot, and records time to first
token, decode speed, seconds per call and peak memory. bf16 is the main row; 8-bit and 4-bit
are extra rows (part 2 treats quantisation as a deployment knob, not the result).
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

from ..config import StudyConfig
from ..episodes import read_episodes
from ..generate import Sampling
from ..generate_mlx import MLXGenerator

log = logging.getLogger(__name__)

PRECISIONS = {"bf16": None, "8bit": 8, "4bit": 4}


def export(hf_path: str, out_dir: str, precision: str) -> Path:
    """mlx-vlm conversion; quantised exports use group size 64 (mlx default)."""
    from mlx_vlm import convert

    out = Path(out_dir) / precision
    if out.exists():
        return out
    bits = PRECISIONS[precision]
    kwargs = {"quantize": bits is not None, **({"q_bits": bits} if bits else {}), "dtype": "bfloat16"}
    convert(hf_path, mlx_path=str(out), **kwargs)
    return out


def machine_info() -> dict:
    info = {"platform": platform.platform(), "machine": platform.machine(), "python": sys.version.split()[0]}
    if sys.platform == "darwin":
        for key, name in (("machdep.cpu.brand_string", "chip"), ("hw.memsize", "memory_bytes")):
            with contextlib.suppress(OSError, subprocess.CalledProcessError):
                info[name] = subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    return info


def sample_prompts(episodes_dir: str, n: int, seed: int = 0) -> list[tuple[str, list[bytes]]]:
    """(prompt, images) of whole runs, picked at random and in the order they were played: a step's time
    depends on what the model remembers of the steps before it."""
    episodes = list(read_episodes(episodes_dir))
    random.Random(seed).shuffle(episodes)
    return [(t.prompt, e.turn_images(t)) for e in episodes for t in e.turns][:n]


def bench(cfg: StudyConfig, mlx_path: str, episodes_dir: str, *, n: int = 100, warmup: int = 3, label: str = "") -> dict:
    import mlx.core as mx

    gen = MLXGenerator(mlx_path)
    sampling = Sampling(temperature=cfg.play.temperature, top_p=cfg.play.top_p,
                        max_new_tokens=cfg.play.max_new_tokens, seed=0)
    prompts = sample_prompts(episodes_dir, n + warmup)
    gen.preread(os.path.commonprefix([text for text, _ in prompts]))
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    calls = []
    for i, (text, images) in enumerate(prompts):
        t0 = time.perf_counter()
        out = gen.generate(text, images, sampling)
        dt = time.perf_counter() - t0
        if i < warmup:
            continue
        decode_s = dt - (out.ttft_s or 0)
        calls.append({"seconds": dt, "ttft_s": out.ttft_s, "prompt_tokens": out.prompt_tokens,
                      "completion_tokens": out.completion_tokens,
                      "decode_tok_s": (out.completion_tokens or 0) / decode_s if decode_s > 0 else None})
    peak = mx.get_peak_memory() if hasattr(mx, "get_peak_memory") else None

    def med(key):
        vals = [c[key] for c in calls if c.get(key) is not None]
        return statistics.median(vals) if vals else None

    return {"label": label or Path(mlx_path).name, "model": mlx_path, "calls": len(calls),
            "seconds_per_call_median": med("seconds"), "ttft_s_median": med("ttft_s"),
            "decode_tok_s_median": med("decode_tok_s"), "prompt_tokens_median": med("prompt_tokens"),
            "completion_tokens_median": med("completion_tokens"),
            "peak_memory_gb": peak / 1e9 if peak else None, "machine": machine_info()}


def write_result(result: dict, out_dir: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{result['label']}.json"
    path.write_text(json.dumps(result, indent=2))
    return path
