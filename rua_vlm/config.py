"""Typed configuration: YAML files map onto these dataclasses, `key.sub=value` overrides on top.

One `StudyConfig` describes the whole study. Every command reads the same file, so the context
window, tool schema and prompt used in SFT, rollouts, teacher scoring and evaluation can't drift
apart. Unknown keys are errors, not silently ignored.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class ContextConfig:
    """How the student's prompt is built from an episode's history (identical in train and test)."""

    keep_observations: int = 1  # observations (tool results) whose images stay in the prompt
    max_history_turns: int = 12  # older assistant/tool exchanges are dropped, the task is kept
    keep_reasoning_turns: int = 0  # earlier turns' reasoning kept; 0 keeps only the current turn's
    tools: str = "compact"  # "compact" (short descriptions) or "neso" (Neso's full MCP schemas)
    image_size: int = 256  # LIBERO render size; both cameras, as in Neso


@dataclass
class ModelConfig:
    student: str = "Qwen/Qwen3.5-2B"
    teacher: str = "molinx-ai/Neso-27B"
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    max_new_tokens: int = 512
    enable_thinking: bool = True


@dataclass
class SimConfig:
    max_actions: int = 200  # Neso's LIBERO evaluation limit (neso.rollout.LIBERO_MAX_ACTIONS)
    max_turns: int = 120  # model calls per episode, including ones without an action
    resolution: int = 256
    workers: int = 16  # parallel simulator processes, one per sim-machine core


@dataclass
class SFTConfig:
    data: str = "data/neso18k"
    output: str = "checkpoints/sft"
    turns_per_episode: int = 8  # assistant turns sampled per episode (0 = all)
    include_subtasks: bool = True  # Neso-18K's pick/place subtask trajectories
    epochs: float = 1.0
    lr: float = 1e-5
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    batch_size: int = 8
    grad_accum: int = 4
    max_seq_len: int = 4096
    freeze_vision: bool = True
    gradient_checkpointing: bool = True
    lora_rank: int = 0  # 0 = full fine-tune; >0 = LoRA (bf16 weights), for 8 GB laptop GPUs
    lora_alpha: int = 128
    eval_every: int = 500
    save_every: int = 1000
    seed: int = 0


@dataclass
class DistillConfig:
    """Semi-OPD: rounds of (student rollouts -> cached teacher top-k -> several epochs of training)."""

    rounds: int = 3
    episodes_per_round: int = 1000
    epochs_per_round: int = 2
    turns_per_episode: int = 8  # sampled turns scored per rollout (0 = all); main cost knob
    top_k: int = 32
    loss: str = "forward_kl_topk"  # or "reverse_kl_sampled" (Thinking Machines style OPD)
    clip: float = 10.0  # per-token loss clip, as in 2612.03077
    renormalize_teacher: bool = True
    success_fraction: float = 1.0  # fraction of successful rollouts scored (Apple's finding: try 0.3)
    lr: float = 1e-6
    batch_size: int = 8
    grad_accum: int = 4
    max_seq_len: int = 4096
    temperature: float = 1.0  # student sampling temperature for rollouts
    teacher_backend: str = "sglang"  # "sglang" (prefill-only server) or "hf"
    teacher_url: str = "http://127.0.0.1:30000"
    output: str = "checkpoints/semi_opd"
    seed: int = 0


@dataclass
class EvalConfig:
    suites: tuple[str, ...] = ("libero_spatial", "libero_pro_spatial", "libero_plus_spatial")
    episodes_per_task: int = 50  # LIBERO protocol: init states 0..49
    env_seeds: tuple[int, ...] = (0, 1, 2)
    temperature: float = 1.0  # Neso's evaluation default
    top_p: float = 0.95
    output: str = "runs/eval"


@dataclass
class MacConfig:
    precisions: tuple[str, ...] = ("bf16", "8bit", "4bit")
    latency_prompts: int = 100
    closed_loop_episodes: int = 50
    subset_episodes: int = 300  # 8/4-bit success subset
    output: str = "runs/mac"


@dataclass
class PricesConfig:
    """Modal list prices in $/hour (modal.com/pricing, checked 2026-12-20). Refresh before running.

    Modal bills GPU, CPU cores and memory separately, per second, so each machine's rate is the sum.
    The two machines here must match infra/modal_app.py.
    """

    a100_80gb: float = 2.689
    l4: float = 0.742
    h100: float = 4.291
    cpu_core: float = 0.0472  # per physical core (2 vCPU)
    memory_gib: float = 0.0080
    # "gpu" machine: teacher scoring, SFT, distillation (and the cost test).
    gpu_machine_cores: float = 8
    gpu_machine_gib: float = 48
    # "sim" machine: student serving + LIBERO workers for rollouts and evaluation.
    sim_machine_cores: float = 16
    sim_machine_gib: float = 32

    @property
    def gpu_machine(self) -> float:
        return self.a100_80gb + self.gpu_machine_cores * self.cpu_core + self.gpu_machine_gib * self.memory_gib

    @property
    def sim_machine(self) -> float:
        return self.l4 + self.sim_machine_cores * self.cpu_core + self.sim_machine_gib * self.memory_gib


@dataclass
class StudyConfig:
    name: str = "rua_local_vlms"
    seed: int = 0
    context: ContextConfig = field(default_factory=ContextConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    distill: DistillConfig = field(default_factory=DistillConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    mac: MacConfig = field(default_factory=MacConfig)
    prices: PricesConfig = field(default_factory=PricesConfig)


def _coerce(tp: Any, value: Any, where: str) -> Any:
    origin = typing.get_origin(tp)
    if dataclasses.is_dataclass(tp):
        if not isinstance(value, dict):
            raise TypeError(f"{where}: expected a mapping")
        return _build(tp, value, where)
    if origin is tuple:
        (item_type, *_) = typing.get_args(tp) or (Any,)
        return tuple(_coerce(item_type, v, where) for v in (value if isinstance(value, (list, tuple)) else [value]))
    if origin in (typing.Union, types.UnionType):
        return value
    if tp is float and isinstance(value, (int, str)) and not isinstance(value, bool):
        try:
            return float(value)  # YAML 1.1 reads "3e-5" as a string
        except ValueError:
            raise TypeError(f"{where}: expected a number, got {value!r}") from None
    if tp in (int, float, str, bool) and not isinstance(value, tp):
        raise TypeError(f"{where}: expected {tp.__name__}, got {value!r}")
    return value


def _build(cls: type, data: dict, where: str = "") -> Any:
    hints = typing.get_type_hints(cls)
    names = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - names
    if unknown:
        raise KeyError(f"Unknown config keys at {where or 'root'}: {sorted(unknown)}")
    kwargs = {k: _coerce(hints[k], v, f"{where}.{k}".lstrip(".")) for k, v in data.items()}
    return cls(**kwargs)


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for key, value in extra.items():
        out[key] = _merge(out[key], value) if isinstance(value, dict) and isinstance(out.get(key), dict) else value
    return out


def _parse_override(text: str) -> dict:
    if "=" not in text:
        raise ValueError(f"Override must look like key.sub=value, got {text!r}")
    dotted, raw = text.split("=", 1)
    value = yaml.safe_load(raw)
    node: dict = {}
    cursor = node
    *parents, leaf = dotted.split(".")
    for part in parents:
        cursor = cursor.setdefault(part, {})
    cursor[leaf] = value
    return node


def load_config(path: str | Path | None = None, overrides: list[str] | tuple[str, ...] = ()) -> StudyConfig:
    """Load a study config. YAML files may `inherit: other.yaml` (relative to the file)."""
    data: dict = {}
    if path is not None:
        data = _load_yaml(Path(path))
    for override in overrides:
        data = _merge(data, _parse_override(override))
    return _build(StudyConfig, data)


def _load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text()) or {}
    parent = data.pop("inherit", None)
    if parent:
        data = _merge(_load_yaml(path.parent / parent), data)
    return data


def to_dict(config: Any) -> dict:
    return dataclasses.asdict(config)
