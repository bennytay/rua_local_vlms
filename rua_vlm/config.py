"""Typed configuration: YAML files map onto these dataclasses, `key.sub=value` overrides on top.

One `StudyConfig` describes the whole study and every command reads the same file, so collection,
training and evaluation can't drift apart. Unknown keys are errors, not silently ignored.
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
class ModelConfig:
    student: str = "Qwen/Qwen3.5-2B"
    teacher: str = "Haodong082399/Fast-RUA-27B-RL"  # its chat template renders every prompt, the student's too
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"


@dataclass
class PlayConfig:
    """How any model plays an episode: Fast-RUA's published LIBERO evaluation settings."""

    max_turns: int = 60
    budget_s: float = 1800.0
    images_max: int = 20  # pictures in one prompt; past this the oldest go, down to images_low
    images_low: int = 14
    max_new_tokens: int = 8192
    temperature: float = 1.0
    top_p: float = 0.95
    sam3_url: str = "http://127.0.0.1:18300"
    workers: int = 6  # episodes at once
    gripper_only: bool = False  # one camera on the gripper and no depth (robot/gripper_only.py), as on the SO-101


@dataclass
class CollectConfig:
    """Teacher runs to train on. Only successful ones are used, so play a few more than needed."""

    per_task: int = 55  # x 10 tasks, for ~500 successes
    recoloured: float = 0.4  # share of runs with a red, blue or yellow bowl (green is held out)
    leave_out: tuple[int, ...] = (4,)  # tasks the teacher can't do: it solved 0 of 10 drawer runs, 90 of 90 others
    output: str = "data/teacher_runs"


@dataclass
class SFTConfig:
    samples: str = "data/sft_samples"
    output: str = "checkpoints/sft"
    epochs: float = 4.0
    lr: float = 1e-5
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    batch_size: int = 2  # whole runs, of about 6 replies each
    grad_accum: int = 2
    max_seq_len: int = 32768  # prompt + reply tokens; longer samples are dropped
    max_skipped_fraction: float = 0.02  # stop training if more than this share of samples is dropped
    freeze_vision: bool = True
    gradient_checkpointing: bool = True
    save_every: int = 0  # extra step-N checkpoints (0 = none; last/ handles resuming)
    seed: int = 0


@dataclass
class DistillConfig:
    """Semi-OPD, only if SFT falls short: practice runs -> cached teacher top-k -> training on them."""

    per_task: int = 11  # practice runs per task, on the tasks the teacher can solve
    recoloured: float = 0.4
    top_k: int = 32
    loss: str = "forward_kl_topk"  # or "reverse_kl_sampled"
    clip: float = 10.0  # per-token loss clip, as in 2612.03077
    renormalize_teacher: bool = True
    epochs: float = 3.0
    lr: float = 5e-6
    batch_size: int = 2
    grad_accum: int = 1
    max_seq_len: int = 32768
    max_skipped_fraction: float = 0.02
    scoring_concurrency: int = 6  # episodes in flight; more evict each other from the prefix cache
    practice: str = "data/practice_runs"
    scored: str = "data/scored_samples"
    output: str = "checkpoints/semi_opd"
    seed: int = 0


@dataclass
class EvalConfig:
    per_task: int = 10  # LIBERO's stored starts 0..9 of each task: 100 attempts per model. Raising it adds attempts
    held_out_colour_per_task: int = 2  # extra attempts with the bowl colour never trained on
    untrained_per_task: int = 3  # the untrained 2B solves next to nothing, slowly: a few attempts show it
    output: str = "runs/eval"


@dataclass
class MacConfig:
    precisions: tuple[str, ...] = ("bf16", "8bit", "4bit")
    latency_prompts: int = 100
    output: str = "runs/mac"


@dataclass
class So101Config:
    """The real arm (robot/so101). Lengths in metres, positions from the arm's base: x forward, y left."""

    port: str = ""  # the follower's USB port; "" = the only one there is
    joint_calibration: str = ""  # LeRobot's file for this arm; "" = the only follower it has saved
    camera: int | str = 0  # its number (`rua so101 cameras`) or, on a Mac, its name: numbers change as others come and go
    camera_size: tuple[int, ...] = (1920, 1080)  # of its pictures; the calibration holds for this size only
    camera_setup: str = ""  # a command to run once the camera is open, such as one that sets its exposure
    camera_other_side: bool = False  # it is on the hand's other side than the official mount: the moving jaw is on the left of its picture
    roll_zero_deg: float = 0.0  # added to the wrist's turn as the joint file has it, if that was made with the hand turned
    calibration: str = "data/so101/calibration.json"  # what `rua so101 calibrate` writes
    # The bowl and plate, measured with a ruler: radius at the rim and of the foot, height from table to rim.
    bowl_rim: float = 0.056
    bowl_base: float = 0.026
    bowl_height: float = 0.053
    plate_rim: float = 0.069
    plate_base: float = 0.045
    plate_height: float = 0.017
    work_x: tuple[float, ...] = (0.12, 0.34)  # the part of the table the look must show
    work_y: tuple[float, ...] = (-0.17, 0.17)
    speed: float = 0.12  # m/s at most
    # Added to x in everything the model is told and says, so that the work area has the coordinates it had in
    # training, where the arm was bigger and stood farther back.
    shift_x: float = 0.35
    # The model picks the thing, the place and the moment; where exactly on the rim to grip and where to let go is
    # worked out for it (robot/so101/aim.py). To be named wherever a result is reported.
    aim_help: bool = False
    grip_force: float = 0.4  # share of the jaw servo's full force; more holds better and heats it more
    step_limit: int = 220  # LIBERO-Spatial's budget, counted as the simulator would
    output: str = "runs/so101"


@dataclass
class PricesConfig:
    """What one hour of each machine costs, for the cost projection. Refresh before renting.

    "gpu" runs anything with the 27B teacher in it, and training; "sim" plays the 2B student.
    `setup_hours` is paid at every machine start (installs, weight downloads).
    """

    provider: str = "runpod"
    gpu_machine: str = "A100 SXM 80GB"
    gpu_per_hour: float = 2.19
    sim_machine: str = "the same A100"
    sim_per_hour: float = 2.19
    setup_hours: float = 0.3


@dataclass
class StudyConfig:
    name: str = "rua_local_vlms"
    seed: int = 0
    model: ModelConfig = field(default_factory=ModelConfig)
    play: PlayConfig = field(default_factory=PlayConfig)
    collect: CollectConfig = field(default_factory=CollectConfig)
    sft: SFTConfig = field(default_factory=SFTConfig)
    distill: DistillConfig = field(default_factory=DistillConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    mac: MacConfig = field(default_factory=MacConfig)
    so101: So101Config = field(default_factory=So101Config)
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
