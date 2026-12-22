"""Episodes on disk: Parquet shards, one row per episode.

A turn keeps the prompt text and images the model was given and the text it wrote back, verbatim.
That is all SFT, teacher scoring and the Mac benchmark need, so none of them rebuilds a prompt.
Prompts repeat a lot from turn to turn, which zstd removes; images are stored once per episode.

Columns: `id`, `turns` (JSON), `images` (list of JPEG bytes), `meta` (JSON: spec, success, ...).
"""

from __future__ import annotations

import glob
import json
import os
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema([
    ("id", pa.string()),
    ("turns", pa.string()),
    ("images", pa.list_(pa.binary())),
    ("meta", pa.string()),
])


@dataclass
class Turn:
    prompt: str  # rendered text, up to where the reply starts
    images: list[int]  # the prompt's images, in placeholder order, as indices into Episode.images
    reply: str  # what the model wrote, without the end-of-turn token
    calls: list[str] = field(default_factory=list)  # names of the tools it called
    code: str | None = None  # the script, when the turn is exactly one `python` call
    error: str | None = None  # why the script failed, or why no call could be read
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float | None = None


@dataclass
class Episode:
    id: str
    turns: list[Turn]
    images: list[bytes] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return bool(self.meta.get("success"))

    def turn_images(self, turn: Turn) -> list[bytes]:
        return [self.images[i] for i in turn.images]

    def to_row(self) -> dict:
        return {"id": self.id, "turns": json.dumps([asdict(t) for t in self.turns], ensure_ascii=False),
                "images": self.images, "meta": json.dumps(self.meta, ensure_ascii=False)}

    @classmethod
    def from_row(cls, row: dict) -> Episode:
        return cls(row["id"], [Turn(**t) for t in json.loads(row["turns"])], row.get("images") or [],
                   json.loads(row["meta"]))


def shard_paths(path: str | os.PathLike | list | tuple) -> list[str]:
    """A file, a directory of *.parquet (recursively), a glob, or a list of any of these."""
    if isinstance(path, (list, tuple)):
        return [f for item in path for f in shard_paths(item)]
    p = str(path)
    if os.path.isdir(p):
        files = sorted(glob.glob(os.path.join(p, "**", "*.parquet"), recursive=True))
    else:
        files = sorted(glob.glob(p))
    if not files:
        raise FileNotFoundError(f"No parquet shards at {p}")
    return files


def read_episodes(path: str | os.PathLike | list, *, with_images: bool = True) -> Iterator[Episode]:
    """Stream episodes without loading whole shards."""
    columns = [c for c in SCHEMA.names if with_images or c != "images"]
    for file in shard_paths(path):
        for batch in pq.ParquetFile(file).iter_batches(columns=columns, batch_size=16):
            yield from map(Episode.from_row, batch.to_pylist())


class EpisodeWriter:
    """Append episodes to numbered shards; safe to resume (skips ids already written).

    A shard is written once `shard_size` episodes are buffered, or once the oldest buffered episode is
    `max_age_s` old (if set), so that a preempted or killed run loses at most that much work.
    """

    def __init__(self, directory: str | os.PathLike, *, shard_size: int = 200, prefix: str = "part",
                 max_age_s: float | None = None):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.shard_size = shard_size
        self.max_age_s = max_age_s
        self._first_at: float | None = None
        self.prefix = prefix
        self._buffer: list[dict] = []
        existing = sorted(self.dir.glob(f"{prefix}-*.parquet"))
        self._next = 1 + max((int(p.stem.rsplit("-", 1)[1]) for p in existing), default=-1)
        self.done_ids: set[str] = set()
        for p in existing:
            self.done_ids.update(pq.read_table(p, columns=["id"]).column("id").to_pylist())

    def write(self, episode: Episode) -> None:
        if episode.id in self.done_ids:
            return
        self._buffer.append(episode.to_row())
        self.done_ids.add(episode.id)
        if self._first_at is None:
            self._first_at = time.monotonic()
        too_old = self.max_age_s is not None and time.monotonic() - self._first_at >= self.max_age_s
        if len(self._buffer) >= self.shard_size or too_old:
            self.flush()

    def flush(self) -> None:
        if not self._buffer:
            return
        table = pa.Table.from_pylist(self._buffer, schema=SCHEMA)
        final = self.dir / f"{self.prefix}-{self._next:05d}.parquet"
        tmp = final.with_suffix(".parquet.tmp")
        pq.write_table(table, tmp, compression="zstd")
        os.replace(tmp, final)
        self._next += 1
        self._buffer.clear()
        self._first_at = None

    def close(self) -> None:
        self.flush()

    def __enter__(self) -> EpisodeWriter:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_metas(path: str | os.PathLike) -> Iterator[dict]:
    """Episode metadata only (fast: no turns or images), each with its `id`."""
    for file in shard_paths(path):
        table = pq.read_table(file, columns=["id", "meta"])
        for eid, meta in zip(table.column("id").to_pylist(), table.column("meta").to_pylist()):
            yield {"id": eid, **(json.loads(meta) if meta else {})}
