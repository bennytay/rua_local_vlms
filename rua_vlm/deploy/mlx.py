"""Export a checkpoint to MLX (bf16, 8-bit, 4-bit) and time it on the Mac.

The timing replays real student prompts taken from evaluation episodes (same context window,
same two 256x256 images), one request at a time as on the robot, and records time to first
token, decode speed, seconds per call and peak memory. bf16 is the main row; 8-bit and 4-bit
are extra rows (part 2 treats quantisation as a deployment knob, not the result).
"""

from __future__ import annotations

import contextlib
import json
import logging
import platform
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

from ..config import StudyConfig
from ..context import ContextBuilder
from ..episodes import read_episodes
from ..policies.generators import MLXGenerator, Sampling
from ..render import PromptRenderer, image_list
from ..tools import get_tools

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


def sample_prompts(episodes_dir: str, builder: ContextBuilder, n: int, seed: int = 0):
    """(prompt, images) pairs from real episodes, spread over turn positions."""
    pairs = []
    for e in read_episodes(episodes_dir):
        for i, m in enumerate(e.messages):
            if m.get("role") == "assistant":
                pairs.append((builder.build(e.instruction, e.messages[:i]), e.images))
    random.Random(seed).shuffle(pairs)
    return pairs[:n]


def bench(cfg: StudyConfig, mlx_path: str, renderer_model: str, episodes_dir: str, *, n: int = 100,
          warmup: int = 3, label: str = "") -> dict:
    import mlx.core as mx

    builder = ContextBuilder(cfg.context)
    renderer = PromptRenderer(renderer_model, enable_thinking=cfg.model.enable_thinking)
    tools = get_tools(cfg.context.tools)
    gen = MLXGenerator(mlx_path)
    sampling = Sampling(temperature=cfg.eval.temperature, top_p=cfg.eval.top_p,
                        max_new_tokens=cfg.model.max_new_tokens, seed=0)
    prompts = sample_prompts(episodes_dir, builder, n + warmup)
    if hasattr(mx, "reset_peak_memory"):
        mx.reset_peak_memory()
    calls = []
    for i, (prompt, images) in enumerate(prompts):
        text = renderer.render(prompt, tools)
        t0 = time.perf_counter()
        out = gen.generate(text, image_list(prompt, images), sampling)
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
