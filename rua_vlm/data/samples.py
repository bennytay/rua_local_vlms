"""Training samples: a reply with the prompt it answered.

| builder          | which turns                                         | used by  |
|------------------|-----------------------------------------------------|----------|
| `sft_samples`    | the teacher's clean turns in runs that succeeded    | SFT      |
| `rollout_samples`| every turn of the student's practice runs           | Semi-OPD |

Both take the prompt and the reply verbatim from the episode, so training sees exactly the text and
images that were played. A sample carries only the images of its own prompt.

A prompt holds the whole run so far, so the prompts of one run repeat each other. `join_turns` therefore
makes one sample per run: the last turn, plus where in its prompt the earlier replies are (and, for
Semi-OPD, the teacher's scores of all of them). The model reads left to right, so learning them all in one
pass is the same as learning each from its own prompt, for about a sixth of the computing.
"""

from __future__ import annotations

import ast
import json
import os
import random
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..episodes import Episode, Turn, shard_paths
from ..render import EOS

# Every learned token costs a row of 248K logits, held several times over by the loss.
MAX_SCORED_TOKENS = 2048


@dataclass
class Sample:
    episode_id: str
    turn: int
    prompt: str
    images: list[bytes]
    target: str  # the reply, with its end-of-turn token
    meta: dict = field(default_factory=dict)
    earlier: list[tuple[int, int]] = field(default_factory=list)  # [start, end) in `prompt` of replies to learn too
    # Teacher scores for the T tokens to learn, earlier replies first (Semi-OPD), from rua_vlm.train.teacher:
    # target_ids [T], topk_ids [T, k], topk_logps [T, k], token_logps [T]
    teacher: dict | None = None

    @property
    def key(self) -> str:
        return f"{self.episode_id}#{self.turn}"


def why_not_clean(turn: Turn) -> str | None:
    """Why a turn should not be imitated, or None. The same rules Fast-RUA used for its own SFT data."""
    if turn.finish_reason == "length":
        return "reply cut off"
    if turn.code is None:
        return "not exactly one python call"
    if turn.error:
        return "script failed"
    try:
        ast.parse(turn.code)
    except (SyntaxError, ValueError):
        return "script does not parse"
    return None


def sft_samples(episode: Episode, dropped: Counter | None = None) -> Iterator[Sample]:
    dropped = Counter() if dropped is None else dropped
    if not episode.success:
        dropped["episode failed"] += len(episode.turns)
        return
    clean = []
    for i, turn in enumerate(episode.turns):
        reason = why_not_clean(turn)
        if reason:
            dropped[reason] += 1
        else:
            clean.append(_sample(episode, i))
    yield from join_turns(clean)


def join_turns(turns: Iterable[Sample]) -> Iterator[Sample]:
    """One run's turns, in order, as few samples as possible: one, unless old images left the prompt or the
    scored replies pass MAX_SCORED_TOKENS (a stuck student goes on for 60 turns)."""
    run = None
    for turn in turns:
        both = None
        if run and run.teacher and turn.teacher:
            both = {k: np.concatenate([run.teacher[k], turn.teacher[k]]) for k in turn.teacher}
        if run and _continues(run, turn) and (both is None or len(both["target_ids"]) <= MAX_SCORED_TOKENS):
            turn = replace(turn, teacher=both,
                           earlier=[*run.earlier, (len(run.prompt), len(run.prompt) + len(run.target))])
        elif run:
            yield run
        run = turn
    if run:
        yield run


def _continues(before: Sample, after: Sample) -> bool:
    return after.prompt.startswith(before.prompt + before.target) and after.images[:len(before.images)] == before.images


def rollout_samples(episode: Episode, *, max_tokens: int | None = None,
                    dropped: Counter | None = None) -> Iterator[Sample]:
    """Every turn, good or bad: the teacher's scores say what it would rather have written.
    Turns longer than `max_tokens` (prompt + reply) are left out, because training couldn't use them."""
    dropped = Counter() if dropped is None else dropped
    for i, turn in enumerate(episode.turns):
        if turn.finish_reason == "length" or not turn.reply:
            dropped["reply cut off or empty"] += 1
        elif max_tokens and (turn.prompt_tokens or 0) + (turn.completion_tokens or 0) + 1 > max_tokens:  # + EOS
            dropped["too long to train on"] += 1
        else:
            yield _sample(episode, i)


def _sample(episode: Episode, i: int) -> Sample:
    turn = episode.turns[i]
    return Sample(episode.id, i, turn.prompt, episode.turn_images(turn), turn.reply.removesuffix(EOS) + EOS,
                  meta={"success": episode.success})


# --- sample shards -------------------------------------------------------------------------
# Built once per dataset so training streams small shuffled rows instead of whole episodes.

def write_samples(samples: Iterable[Sample], directory: str, *, shard_size: int = 500,
                  seed: int | None = 0, buckets: int = 8, prefix: str = "samples") -> int:
    """Stream samples into shards. With a seed, rows go to random buckets (a streaming shuffle):
    neighbouring turns of one episode end up in different shards, and readers add a buffer."""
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
    return pa.schema([("key", pa.string()), ("episode_id", pa.string()), ("turn", pa.int32()),
                      ("prompt", pa.string()), ("target", pa.string()),
                      ("images", pa.list_(pa.binary())), ("meta", pa.string()),
                      ("earlier", pa.list_(pa.list_(pa.int32()))),
                      ("teacher_k", pa.int32()), ("target_ids", pa.list_(pa.int32())),
                      ("topk_ids", pa.list_(pa.int32())), ("topk_logps", pa.list_(pa.float32())),
                      ("token_logps", pa.list_(pa.float32()))])


SAMPLE_SCHEMA = _schema()


def _row(s: Sample) -> dict:
    t = s.teacher or {}
    return {
        "key": s.key, "episode_id": s.episode_id, "turn": s.turn,
        "prompt": s.prompt, "target": s.target, "images": s.images, "meta": json.dumps(s.meta),
        "earlier": [list(span) for span in s.earlier],
        "teacher_k": int(np.shape(t["topk_ids"])[1]) if t else None,
        **{k: (np.asarray(t[k]).reshape(-1).tolist() if t else None)
           for k in ("target_ids", "topk_ids", "topk_logps", "token_logps")},
    }


def _teacher(row: dict) -> dict | None:
    if not row.get("teacher_k"):
        return None
    k = row["teacher_k"]
    return {"target_ids": np.asarray(row["target_ids"], dtype=np.int64),
            "topk_ids": np.asarray(row["topk_ids"], dtype=np.int64).reshape(-1, k),
            "topk_logps": np.asarray(row["topk_logps"], dtype=np.float32).reshape(-1, k),
            "token_logps": np.asarray(row["token_logps"], dtype=np.float32)}


def read_samples(path: str, *, shuffle_buffer: int = 0, seed: int = 0, shards: list[str] | None = None) -> Iterator[Sample]:
    files = shards if shards is not None else shard_paths(path)
    rng = random.Random(seed)
    files = list(files)
    if shuffle_buffer:
        rng.shuffle(files)
    buffer: list[Sample] = []
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(batch_size=64):
            for row in batch.to_pylist():
                s = Sample(row["episode_id"], row["turn"], row["prompt"], row["images"] or [], row["target"],
                           json.loads(row["meta"]), [tuple(span) for span in row["earlier"]], _teacher(row))
                if not shuffle_buffer:
                    yield s
                    continue
                buffer.append(s)
                if len(buffer) >= shuffle_buffer:
                    yield buffer.pop(rng.randrange(len(buffer)))
    rng.shuffle(buffer)
    yield from buffer


def count_samples(path: str | list[str]) -> int:
    return sum(pq.ParquetFile(f).metadata.num_rows for f in shard_paths(path))
