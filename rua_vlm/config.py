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
    max_new_tokens: int = 4096  # reply cap in rollouts and eval; 0.34% of Neso-18K's turns are longer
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
    max_seq_len: int = 8192  # prompt + reply tokens; longer samples are dropped (Neso-18K p99.5 = 7.7K)
    max_skipped_fraction: float = 0.05  # stop training if more than this share of samples is dropped
    freeze_vision: bool = True
    gradient_checkpointing: bool = True
    lora_rank: int = 0  # 0 = full fine-tune; >0 = LoRA (bf16 weights), for 8 GB laptop GPUs
    lora_alpha: int = 128
    eval_every: int = 500
    save_every: int = 0  # extra step-N checkpoints (0 = none; last/ handles resuming)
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
    expected_success: float = 0.5  # student success rate assumed by the cost projection
    lr: float = 1e-6
    batch_size: int = 8
    grad_accum: int = 4
    max_seq_len: int = 8192
    max_skipped_fraction: float = 0.05
    temperature: float = 1.0  # student sampling temperature for rollouts
    teacher_backend: str = "sglang"  # "sglang" (prefill-only server) or "hf"
    teacher_url: str = "http://127.0.0.1:30000"
    scoring_concurrency: int = 6  # episodes in flight; more evict each other from the prefix cache (cost test)
    output: str = "checkpoints/semi_opd"
    seed: int = 0

    def success_fraction_cost(self) -> float:
        """Share of rollouts that get scored: all failures plus `success_fraction` of successes."""
        return (1 - self.expected_success) + self.expected_success * self.success_fraction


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
    """What one hour of each machine costs, for the cost projection. Refresh before renting.

    Three machines: "gpu" (A100 80GB: teacher scoring, SFT, distillation, the cost test), "sim"
    (a small GPU for the 2B student plus CPU cores for LIBERO workers: rollouts and evaluation) and
    "cpu" (Neso-18K download and conversion). `setup_hours` is paid at every machine start
    (environment install, weight download); the plan keeps starts few.
    """

    provider: str = "runpod"
    gpu_machine: str = "A100 SXM 80GB"
    gpu_per_hour: float = 1.39
    sim_machine: str = "RTX 4090/3090/A5000 pod, 16+ vCPU"
    sim_per_hour: float = 0.34
    sim_cores: int = 10  # physical-core equivalents for LIBERO workers (throughput scales with these)
    cpu_machine: str = "CPU pod, 8 vCPU"
    cpu_per_hour: float = 0.12
    setup_hours: float = 0.35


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
