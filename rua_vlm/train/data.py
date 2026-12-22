"""Streaming encoded batches from sample shards into the trainer.

Samples vary a lot in length (a turn early in an episode vs one with 12 exchanges of history), and
a batch is padded to its longest sample. So each worker gathers `bucket_batches` batches' worth of
encoded samples, sorts them by length, cuts them into batches and yields those batches in random
order: padding drops sharply while the data order stays random at the batch level.

The encoder drops samples it can't use (over `max_seq_len`, or misaligned with the teacher). The
stream counts them across workers and raises once they exceed `max_skipped_fraction`, so a limit
that is too low stops the run in its first steps instead of quietly training on what is left.
"""

from __future__ import annotations

import random
from functools import partial

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ..data.samples import read_samples
from ..episodes import shard_paths
from .collate import SampleEncoder, collate

MIN_SAMPLES_FOR_SKIP_CHECK = 200  # judge the skipped share only once it means something


class TooManySkipped(RuntimeError):
    pass


class EncodedStream(IterableDataset):
    """Encodes samples in DataLoader workers; each worker reads a disjoint set of shards."""

    def __init__(self, path: str | list[str], encoder: SampleEncoder, *, shuffle_buffer: int = 512, seed: int = 0,
                 epochs: float = 1.0, skip: int = 0, batch_size: int = 1, bucket_batches: int = 16,
                 max_skipped_fraction: float = 0.05, num_workers: int = 0):
        self.files = shard_paths(path)
        self.max_skipped_fraction = max_skipped_fraction
        # One row per worker: samples read, over-length, misaligned. In shared memory, because each
        # DataLoader worker counts on its own copy of the encoder.
        self.counts = torch.zeros((max(1, num_workers), 3), dtype=torch.long).share_memory_()
        self.skip = skip  # samples to pass over unencoded when resuming (split across workers)
        self.batch_size = batch_size
        self.bucket_batches = bucket_batches
        self.encoder = encoder
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self.epochs = epochs

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        mine = self.files[worker::workers]
        if not mine:
            return
        to_skip = self.skip // workers
        rng = random.Random(self.seed * 7919 + worker)
        bucket: list = []
        epoch = 0
        while epoch < max(1, int(round(self.epochs + 0.4999))):
            for sample in read_samples("", shards=mine, shuffle_buffer=self.shuffle_buffer,
                                       seed=self.seed + 1000 * epoch + worker):
                if to_skip:
                    to_skip -= 1
                    continue
                encoded = self.encoder.encode(sample)
                self.counts[worker, 0] += 1
                if encoded is None:
                    self.counts[worker, 1] = self.encoder.skipped
                    self.counts[worker, 2] = self.encoder.misaligned
                self._check_skipped()
                if encoded is None:
                    continue
                bucket.append(encoded)
                if len(bucket) >= self.batch_size * self.bucket_batches:
                    yield from self._drain(bucket, rng)
                    bucket = []
            epoch += 1
        yield from self._drain(bucket, rng)

    def _check_skipped(self) -> None:
        read, long, misaligned = self.counts.sum(0).tolist()
        if read >= MIN_SAMPLES_FOR_SKIP_CHECK and long + misaligned > self.max_skipped_fraction * read:
            raise TooManySkipped(f"{self.skip_report()}: more than max_skipped_fraction={self.max_skipped_fraction:g}. "
                                 f"Raise max_seq_len (now {self.encoder.max_seq_len}) if they are over-length.")

    def skip_report(self) -> str:
        read, long, misaligned = self.counts.sum(0).tolist()
        return (f"skipped {long + misaligned} of {read} samples read "
                f"({long} over-length, {misaligned} misaligned with the teacher)")

    def _drain(self, bucket: list, rng: random.Random):
        if self.bucket_batches <= 1 or self.batch_size <= 1:
            yield from bucket
            return
        bucket = sorted(bucket, key=lambda e: len(e.input_ids))
        batches = [bucket[i:i + self.batch_size] for i in range(0, len(bucket), self.batch_size)]
        rng.shuffle(batches)
        for b in batches:
            yield from b


def make_loader(path: str | list[str], encoder: SampleEncoder, *, batch_size: int, pad_id: int, num_workers: int = 4,
                seed: int = 0, epochs: float = 1.0, skip: int = 0, bucket_batches: int = 16,
                max_skipped_fraction: float = 0.05) -> DataLoader:
    stream = EncodedStream(path, encoder, seed=seed, epochs=epochs, skip=skip, batch_size=batch_size,
                           bucket_batches=bucket_batches, max_skipped_fraction=max_skipped_fraction,
                           num_workers=num_workers)
    return DataLoader(stream, batch_size=batch_size, num_workers=num_workers,
                      collate_fn=partial(collate, pad_id=pad_id), persistent_workers=False,
                      prefetch_factor=4 if num_workers else None, pin_memory=torch.cuda.is_available())


def steps_for(n_samples: int, batch_size: int, grad_accum: int, epochs: float) -> int:
    return max(1, int(n_samples * epochs / (batch_size * grad_accum)))
