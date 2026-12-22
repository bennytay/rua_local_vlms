"""Text generators: prompt text + images in, sampled reply out.

| spec                     | where                          | notes                                    |
|--------------------------|--------------------------------|------------------------------------------|
| `sglang:http://host:port`| cloud GPUs, teacher or student | `/generate` with raw text                |
| `mlx:/path/to/model`     | the Mac                        | in-process mlx-vlm                       |
| `hf:/path/or/hub-id`     | anywhere with torch            | slow reference                           |
| `script:/path/to/file.py`| tests                          | the file's cells (split at `# %%`), one a turn |

Specs are strings so worker processes can build the generator themselves.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from .render import EOS, image_data_uri


@dataclass
class Sampling:
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 20
    max_new_tokens: int = 4096
    seed: int | None = None
    stop: tuple[str, ...] = (EOS,)


@dataclass
class Generation:
    text: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float | None = None
    ttft_s: float | None = None
    finish_reason: str | None = None


class Generator(Protocol):
    """Called from one thread at a time. A failed request raises; the caller decides on retries."""

    def generate(self, text: str, images: list[bytes], sampling: Sampling) -> Generation: ...


class PromptRefused(Exception):
    """The server will never answer this prompt (longer than its context); retrying is useless."""


class SGLangGenerator:
    """SGLang's native `/generate`: exact prompt text, no server-side template."""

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
            body["image_data"] = [image_data_uri(b) for b in images]
        start = time.perf_counter()
        r = self.client.post(self.url + "/generate", json=body)
        if r.status_code == 400:
            raise PromptRefused(r.text[:500])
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


class ScriptGenerator:
    """Replays a file of cells as if a model had written them, then calls finish."""

    def __init__(self, path: str):
        cells = Path(path).read_text().split("# %%")
        self.cells = [body for c in cells if (body := c.partition("\n")[2].strip("\n"))]
        self.turn = 0

    def generate(self, text: str, images: list[bytes], sampling: Sampling) -> Generation:
        if self.turn < len(self.cells):
            call = f"<function=python>\n<parameter=code>\n{self.cells[self.turn]}\n</parameter>\n</function>"
        else:
            call = ("<function=finish>\n<parameter=status>\nkeep_partial\n</parameter>\n"
                    "<parameter=summary>\nscript done\n</parameter>\n</function>")
        self.turn += 1
        return Generation(text=f"<tool_call>\n{call}\n</tool_call>", finish_reason="stop")


def make_generator(spec: str) -> Generator:
    kind, _, target = spec.partition(":")
    if kind == "sglang":
        return SGLangGenerator(target)
    if kind == "mlx":
        return MLXGenerator(target)
    if kind == "script":
        return ScriptGenerator(target)
    if kind == "hf":
        from .train.modeling import load_student

        return HFGenerator(*load_student(target))
    raise ValueError(f"unknown model spec {spec!r}: use sglang:, mlx:, hf: or script:")
