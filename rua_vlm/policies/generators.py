"""Text generators: rendered prompt text + images in, sampled completion out.

| generator          | where                      | notes                                              |
|--------------------|----------------------------|----------------------------------------------------|
| SGLangGenerator    | cloud GPUs (student, teacher) | `/generate` with raw text and base64 images         |
| MLXGenerator       | the M2 Air                 | in-process mlx-vlm, bf16 / 8-bit / 4-bit weights    |
| HFGenerator        | anywhere with torch        | slow reference; tests and debugging                |

All return a `Generation`; `ModelPolicy` (rua_vlm.policies.model) turns it into a tool call.
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass
from typing import Protocol


@dataclass
class Sampling:
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    max_new_tokens: int = 4096
    seed: int | None = None
    stop: tuple[str, ...] = ("<|im_end|>",)


@dataclass
class Generation:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float | None = None
    ttft_s: float | None = None
    finish_reason: str | None = None


class Generator(Protocol):
    def generate(self, text: str, images: list[bytes], sampling: Sampling) -> Generation: ...


class SGLangGenerator:
    """SGLang's native `/generate`: exact prompt text, images as base64 PNG, no server-side template."""

    def __init__(self, url: str, timeout: float = 1200.0):
        import httpx

        self.url = url.rstrip("/")
        self.client = httpx.Client(timeout=timeout)

    def generate(self, text: str, images: list[bytes], sampling: Sampling) -> Generation:
        params = {"temperature": sampling.temperature, "top_p": sampling.top_p, "top_k": sampling.top_k,
                  "max_new_tokens": sampling.max_new_tokens, "stop": list(sampling.stop),
                  "no_stop_trim": False}
        if sampling.seed is not None:
            params["sampling_seed"] = sampling.seed
        body = {"text": text, "sampling_params": params}
        if images:
            body["image_data"] = ["data:image/png;base64," + base64.b64encode(b).decode() for b in images]
        start = time.perf_counter()
        r = self.client.post(self.url + "/generate", json=body)
        r.raise_for_status()
        out = r.json()
        meta = out.get("meta_info", {})
        finish = meta.get("finish_reason")
        return Generation(
            text=out["text"],
            prompt_tokens=meta.get("prompt_tokens"),
            completion_tokens=meta.get("completion_tokens"),
            latency_s=time.perf_counter() - start,
            finish_reason=finish.get("type") if isinstance(finish, dict) else finish,
        )


class MLXGenerator:
    """mlx-vlm on Apple silicon. Streams so time-to-first-token is measured, not estimated."""

    def __init__(self, model_path: str):
        from mlx_vlm import load

        self.model, self.processor = load(model_path)

    def generate(self, text: str, images: list[bytes], sampling: Sampling) -> Generation:
        import io

        from mlx_vlm import stream_generate
        from PIL import Image

        pil = [Image.open(io.BytesIO(b)).convert("RGB") for b in images]
        start = time.perf_counter()
        ttft, pieces, last = None, [], None
        for chunk in stream_generate(self.model, self.processor, text, image=pil or None,
                                     max_tokens=sampling.max_new_tokens, temperature=sampling.temperature,
                                     top_p=sampling.top_p):
            if ttft is None:
                ttft = time.perf_counter() - start
            pieces.append(chunk.text)
            last = chunk
            if any(s in "".join(pieces[-4:]) for s in sampling.stop):
                break
        out = "".join(pieces)
        for s in sampling.stop:
            out = out.split(s, 1)[0]
        return Generation(
            text=out,
            prompt_tokens=getattr(last, "prompt_tokens", None),
            completion_tokens=getattr(last, "generation_tokens", None),
            latency_s=time.perf_counter() - start,
            ttft_s=ttft,
            finish_reason="stop" if last is not None and getattr(last, "generation_tokens", 0) < sampling.max_new_tokens
            else "length",
        )


class HFGenerator:
    """transformers `generate`; slow, but needs nothing beyond torch."""

    def __init__(self, model, processor, device: str | None = None):
        self.model, self.processor = model, processor
        self.device = device or next(model.parameters()).device

    def generate(self, text: str, images: list[bytes], sampling: Sampling) -> Generation:
        import io

        import torch
        from PIL import Image

        pil = [Image.open(io.BytesIO(b)).convert("RGB") for b in images]
        inputs = self.processor(text=[text], images=pil or None, return_tensors="pt").to(self.device)
        n_prompt = inputs["input_ids"].shape[1]
        start = time.perf_counter()
        with torch.no_grad():
            if sampling.seed is not None:
                torch.manual_seed(sampling.seed)
            out = self.model.generate(**inputs, max_new_tokens=sampling.max_new_tokens,
                                      do_sample=sampling.temperature > 0, temperature=max(sampling.temperature, 1e-5),
                                      top_p=sampling.top_p, top_k=sampling.top_k)
        new = out[0, n_prompt:]
        text_out = self.processor.tokenizer.decode(new, skip_special_tokens=False)
        for s in sampling.stop:
            text_out = text_out.split(s, 1)[0]
        return Generation(text=text_out, prompt_tokens=n_prompt, completion_tokens=int(new.shape[0]),
                          latency_s=time.perf_counter() - start,
                          finish_reason="length" if new.shape[0] >= sampling.max_new_tokens else "stop")
