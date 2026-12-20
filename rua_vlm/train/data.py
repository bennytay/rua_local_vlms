"""Streaming encoded batches from sample shards into the trainer."""

from __future__ import annotations

from functools import partial

import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ..data.samples import read_samples
from ..episodes import shard_paths
from .collate import SampleEncoder, collate


class EncodedStream(IterableDataset):
    """Encodes samples in DataLoader workers; each worker reads a disjoint set of shards."""

    def __init__(self, path: str | list[str], encoder: SampleEncoder, *, shuffle_buffer: int = 512, seed: int = 0,
                 epochs: float = 1.0, skip: int = 0):
        self.files = shard_paths(path)
        self.skip = skip  # samples to pass over unencoded when resuming (split across workers)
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
        epoch = 0
        while epoch < max(1, int(round(self.epochs + 0.4999))):
            for sample in read_samples("", shards=mine, shuffle_buffer=self.shuffle_buffer,
                                       seed=self.seed + 1000 * epoch + worker):
                if to_skip:
                    to_skip -= 1
                    continue
                encoded = self.encoder.encode(sample)
                if encoded is not None:
                    yield encoded
            epoch += 1


def make_loader(path: str | list[str], encoder: SampleEncoder, *, batch_size: int, pad_id: int, num_workers: int = 4,
                seed: int = 0, epochs: float = 1.0, skip: int = 0) -> DataLoader:
    stream = EncodedStream(path, encoder, seed=seed, epochs=epochs, skip=skip)
    return DataLoader(stream, batch_size=batch_size, num_workers=num_workers,
                      collate_fn=partial(collate, pad_id=pad_id), persistent_workers=False,
                      prefetch_factor=4 if num_workers else None, pin_memory=torch.cuda.is_available())


def steps_for(n_samples: int, batch_size: int, grad_accum: int, epochs: float) -> int:
    return max(1, int(n_samples * epochs / (batch_size * grad_accum)))
