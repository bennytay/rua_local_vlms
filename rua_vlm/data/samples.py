"""Training samples: one assistant turn with the prompt the student would have seen for it.

| builder          | target                              | used by               |
|------------------|-------------------------------------|-----------------------|
| `sft_samples`    | the episode's own assistant turn    | SFT on Neso-18K       |
| `rollout_samples`| the student's sampled text, verbatim | Semi-OPD (teacher-scored) |

Prompts come from `ContextBuilder`, so they match rollouts token for token. Each sample carries
only the images its prompt uses, renumbered from 0.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

from ..chat import Message
from ..context import ContextBuilder
from ..episodes import Episode


@dataclass
class Sample:
    episode_id: str
    turn: int  # index of the target in the episode body
    prompt: list[Message]
    images: list[bytes]
    target: Message | None = None  # rendered by the chat template
    target_text: str | None = None  # used verbatim (sampled completions)
    meta: dict = field(default_factory=dict)
    # Teacher scores for the target tokens (Semi-OPD), from rua_vlm.train.teacher:
    # target_ids [T], topk_ids [T, k], topk_logps [T, k], token_logps [T]
    teacher: dict | None = None

    @property
    def key(self) -> str:
        return f"{self.episode_id}#{self.turn}"


def compact_images(prompt: list[Message], images: list[bytes]) -> tuple[list[Message], list[bytes]]:
    """Keep only the images the prompt uses, renumbered in order."""
    mapping: dict[int, int] = {}
    kept: list[bytes] = []
    out = []
    for m in prompt:
        content = m.get("content")
        if isinstance(content, list) and any(p.get("type") == "image" for p in content):
            m = copy.copy(m)
            parts = []
            for p in content:
                if p.get("type") == "image":
                    if p["index"] not in mapping:
                        mapping[p["index"]] = len(kept)
                        kept.append(images[p["index"]])
                    p = {"type": "image", "index": mapping[p["index"]]}
                parts.append(p)
            m["content"] = parts
        out.append(m)
    return out, kept


def _pick_turns(indices: list[int], k: int, rng: random.Random) -> list[int]:
    if k <= 0 or k >= len(indices):
        return indices
    return sorted(rng.sample(indices, k))


def _strip_private(message: Message) -> Message:
    return {k: v for k, v in message.items() if k != "raw"}


def sft_samples(episode: Episode, builder: ContextBuilder, *, turns_per_episode: int = 0,
                rng: random.Random | None = None) -> list[Sample]:
    rng = rng or random.Random(0)
    body = episode.messages
    turns = [i for i, m in enumerate(body) if m.get("role") == "assistant"]
    out = []
    for i in _pick_turns(turns, turns_per_episode, rng):
        prompt, images = compact_images(builder.build(episode.instruction, body[:i]), episode.images)
        out.append(Sample(episode.id, i, prompt, images, target=_strip_private(body[i]),
                          meta={"source": episode.meta.get("source")}))
    return out


def rollout_samples(episode: Episode, builder: ContextBuilder) -> list[Sample]:
    """Semi-OPD: every turn the student sampled, with its exact text as the target."""
    body = episode.messages
    out = []
    for i, m in enumerate(body):
        if m.get("role") != "assistant" or not m.get("raw"):
            continue
        prompt, images = compact_images(builder.build(episode.instruction, body[:i]), episode.images)
        out.append(Sample(episode.id, i, prompt, images, target_text=m["raw"],
                          meta={"source": "rollout", "success": episode.success}))
    return out


def dataset_rollout_samples(episode: Episode, builder: ContextBuilder, renderer, tools: list[dict] | None) -> list[Sample]:
    """Like `rollout_samples`, for dataset episodes (Neso-18K), whose turns have no sampled `raw` text:
    the target is the assistant turn rendered by the student template (what SFT trains toward).
    Step 0 scores these to time the teacher on turns of realistic length."""
    body = episode.messages
    out = []
    for i, m in enumerate(body):
        if m.get("role") != "assistant":
            continue
        prompt, images = compact_images(builder.build(episode.instruction, body[:i]), episode.images)
        _, target_text = renderer.split_target(prompt, m, tools)
        out.append(Sample(episode.id, i, prompt, images, target_text=target_text,
                          meta={"source": "dataset", "success": episode.success}))
    return out


def iter_samples(episodes: Iterable[Episode], fn, **kwargs) -> Iterator[Sample]:
    for e in episodes:
        yield from fn(e, **kwargs)


# --- sample shards -------------------------------------------------------------------------
# Built once per dataset (`rua samples build`) so training streams small rows instead of
# re-reading 45 GB of episodes. Rows are shuffled across the whole dataset before writing.

def write_samples(samples: Iterable[Sample], directory: str, *, shard_size: int = 2000,
                  seed: int | None = 0, buckets: int = 16, prefix: str = "samples") -> int:
    """Stream samples into shards. With a seed, rows go to random buckets (a streaming shuffle):
    neighbouring turns of one episode end up in different shards, and readers add a buffer."""
    import os
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq

    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    n_buckets = buckets if seed is not None else 1
    pending: list[list[dict]] = [[] for _ in range(n_buckets)]
    counter = {"shard": len(list(out.glob(f"{prefix}-*.parquet"))), "rows": 0}

    def flush(rows: list[dict]) -> None:
        if not rows:
            return
        tmp = out / f"{prefix}-{counter['shard']:05d}.parquet.tmp"
        pq.write_table(pa.Table.from_pylist(rows, schema=SAMPLE_SCHEMA), tmp, compression="zstd")
        os.replace(tmp, out / f"{prefix}-{counter['shard']:05d}.parquet")
        counter["shard"] += 1
        rows.clear()

    for sample in samples:
        bucket = pending[rng.randrange(n_buckets)]
        bucket.append(_row(sample))
        counter["rows"] += 1
        if len(bucket) >= shard_size:
            flush(bucket)
    for bucket in pending:
        flush(bucket)
    return counter["rows"]


def _schema():
    import pyarrow as pa

    return pa.schema([("key", pa.string()), ("episode_id", pa.string()), ("turn", pa.int32()),
                      ("prompt", pa.string()), ("target", pa.string()), ("target_text", pa.string()),
                      ("images", pa.list_(pa.binary())), ("meta", pa.string()),
                      ("teacher_k", pa.int32()), ("target_ids", pa.list_(pa.int32())),
                      ("topk_ids", pa.list_(pa.int32())), ("topk_logps", pa.list_(pa.float32())),
                      ("token_logps", pa.list_(pa.float32()))])


SAMPLE_SCHEMA = _schema()


def _row(s: Sample) -> dict:
    import json

    import numpy as np

    t = s.teacher or {}
    return {
        "key": s.key, "episode_id": s.episode_id, "turn": s.turn,
        "prompt": json.dumps(s.prompt, ensure_ascii=False),
        "target": json.dumps(s.target, ensure_ascii=False) if s.target is not None else None,
        "target_text": s.target_text, "images": s.images, "meta": json.dumps(s.meta),
        "teacher_k": int(np.shape(t["topk_ids"])[1]) if t else None,
        **{k: (np.asarray(t[k]).reshape(-1).tolist() if t else None)
           for k in ("target_ids", "topk_ids", "topk_logps", "token_logps")},
    }


def _teacher(row: dict) -> dict | None:
    import numpy as np

    if not row.get("teacher_k"):
        return None
    k = row["teacher_k"]
    return {"target_ids": np.asarray(row["target_ids"], dtype=np.int64),
            "topk_ids": np.asarray(row["topk_ids"], dtype=np.int64).reshape(-1, k),
            "topk_logps": np.asarray(row["topk_logps"], dtype=np.float32).reshape(-1, k),
            "token_logps": np.asarray(row["token_logps"], dtype=np.float32)}


def read_samples(path: str, *, shuffle_buffer: int = 0, seed: int = 0, shards: list[str] | None = None) -> Iterator[Sample]:
    import json

    import pyarrow.parquet as pq

    from ..episodes import shard_paths

    files = shards if shards is not None else shard_paths(path)
    rng = random.Random(seed)
    files = list(files)
    if shuffle_buffer:
        rng.shuffle(files)
    buffer: list[Sample] = []
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                s = Sample(row["episode_id"], row["turn"], json.loads(row["prompt"]), row["images"] or [],
                           target=json.loads(row["target"]) if row["target"] else None,
                           target_text=row["target_text"], meta=json.loads(row["meta"] or "{}"),
                           teacher=_teacher(row))
                if not shuffle_buffer:
                    yield s
                    continue
                buffer.append(s)
                if len(buffer) >= shuffle_buffer:
                    yield buffer.pop(rng.randrange(len(buffer)))
    rng.shuffle(buffer)
    yield from buffer


def count_samples(path: str | list[str]) -> int:
    import pyarrow.parquet as pq

    from ..episodes import shard_paths

    return sum(pq.ParquetFile(f).metadata.num_rows for f in shard_paths(path))
