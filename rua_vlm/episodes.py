"""Episodes on disk: Parquet shards with the same layout as Neso-18K.

Columns: `id` (str), `messages` (JSON str, see rua_vlm.chat), `images` (list of PNG bytes,
in dialogue order) and `meta` (JSON str: source, suite, task, init_state, success, timings, ...).
Converted Neso-18K data, student rollouts and eval runs all use it, so every reader
(SFT, scoring, summaries) handles all of them.
"""

from __future__ import annotations

import glob
import json
import os
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .chat import Message

SCHEMA = pa.schema([
    ("id", pa.string()),
    ("messages", pa.string()),
    ("images", pa.list_(pa.binary())),
    ("meta", pa.string()),
])


@dataclass
class Episode:
    id: str
    messages: list[Message]
    images: list[bytes] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        return bool(self.meta.get("success"))

    @property
    def instruction(self) -> str:
        return str(self.meta.get("instruction", ""))

    def to_row(self) -> dict:
        return {
            "id": self.id,
            "messages": json.dumps(self.messages, ensure_ascii=False),
            "images": list(self.images),
            "meta": json.dumps(self.meta, ensure_ascii=False, default=_json_default),
        }

    @classmethod
    def from_row(cls, row: dict) -> Episode:
        images = [_image_bytes(x) for x in (row.get("images") or [])]
        meta = row.get("meta")
        return cls(
            id=str(row["id"]),
            messages=json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"],
            images=images,
            meta=json.loads(meta) if isinstance(meta, str) and meta else (meta or {}),
        )


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def _image_bytes(value: Any) -> bytes:
    """Accept raw bytes or the HF `Image` feature's {"bytes": ..., "path": ...} struct."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, dict) and value.get("bytes") is not None:
        return bytes(value["bytes"])
    if isinstance(value, dict) and value.get("path"):
        return Path(value["path"]).read_bytes()
    raise TypeError(f"Unsupported image cell: {type(value).__name__}")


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


def read_episodes(path: str | os.PathLike, *, with_images: bool = True, ids: set[str] | None = None,
                  batch_size: int = 16) -> Iterator[Episode]:
    """Stream episodes without loading whole shards (Neso-18K is ~45 GB)."""
    columns = ["id", "messages", "images", "meta"]
    for file in shard_paths(path):
        pf = pq.ParquetFile(file)
        names = set(pf.schema_arrow.names)
        wanted = [c for c in columns if c in names and (with_images or c != "images")]
        for batch in pf.iter_batches(columns=wanted, batch_size=batch_size):
            for row in batch.to_pylist():
                if ids is not None and str(row["id"]) not in ids:
                    continue
                yield Episode.from_row(row)


def count_episodes(path: str | os.PathLike) -> int:
    return sum(pq.ParquetFile(f).metadata.num_rows for f in shard_paths(path))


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

    def write_all(self, episodes: Iterable[Episode]) -> None:
        for e in episodes:
            self.write(e)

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
    """Episode metadata only (fast: no messages or images), each with its `id`."""
    for file in shard_paths(path):
        table = pq.read_table(file, columns=["id", "meta"])
        for eid, meta in zip(table.column("id").to_pylist(), table.column("meta").to_pylist()):
            yield {"id": eid, **(json.loads(meta) if meta else {})}
