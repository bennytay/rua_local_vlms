"""Policies and how to build one from a short spec string.

    scripted[:NOISE]             the pilot's privileged expert (NOISE: target jitter in metres)
    sglang:http://host:30000     a model served by SGLang (student or teacher)
    mlx:/path/to/mlx-model       mlx-vlm on the Mac
    hf:/path/or/hub-id           transformers generate (reference, slow)

Specs are strings so worker processes can rebuild the policy themselves.
"""

from __future__ import annotations

from .base import Policy, PolicyOutput
from .generators import Sampling


def make_policy(spec: str, *, model: str, sampling: Sampling, enable_thinking: bool = True,
                template_kwargs: dict | None = None) -> Policy:
    """`model` names the checkpoint whose chat template renders the prompt."""
    if spec == "scripted" or spec.startswith("scripted:"):
        from .scripted import ScriptedExpert

        noise = float(spec.partition(":")[2] or 0.0)
        return ScriptedExpert(noise=noise, seed=sampling.seed or 0)
    kind, _, target = spec.partition(":")
    from ..render import PromptRenderer
    from .model import ModelPolicy

    renderer = PromptRenderer(model, enable_thinking=enable_thinking, template_kwargs=template_kwargs)
    if kind == "sglang":
        from .generators import SGLangGenerator

        return ModelPolicy(f"{model}@sglang", renderer, SGLangGenerator(target), sampling)
    if kind == "mlx":
        from .generators import MLXGenerator

        return ModelPolicy(f"{target}@mlx", renderer, MLXGenerator(target), sampling)
    if kind == "hf":
        from ..train.modeling import load_student
        from .generators import HFGenerator

        net, processor = load_student(target)
        return ModelPolicy(f"{target}@hf", renderer, HFGenerator(net, processor), sampling)
    raise ValueError(f"Unknown policy spec {spec!r}")


__all__ = ["Policy", "PolicyOutput", "Sampling", "make_policy"]
