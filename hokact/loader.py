"""Chunked 3D volume DataLoader preserving deterministic physical batch boundaries."""

import math

import torch
from torch.utils.data import DataLoader


def combine(parts):
    first = parts[0]
    if torch.is_tensor(first):
        return torch.cat(parts, dim=0)
    if isinstance(first, dict):
        return {key: combine([part[key] for part in parts]) for key in first}
    if isinstance(first, (tuple, list)):
        return [value for part in parts for value in part]
    raise TypeError(f"Unsupported collated field: {type(first)}")


class PhysicalBatchLoader:
    def __init__(self, dataset, batch_size, training, plan, worker_init_fn=None, seed=42):
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.training = bool(training)
        workers = plan["num_workers"]
        options = dict(
            num_workers=workers,
            pin_memory=False,
            worker_init_fn=worker_init_fn,
            generator=torch.Generator().manual_seed(seed),
        )
        if workers:
            options.update(prefetch_factor=1, persistent_workers=False)
        self.inner = DataLoader(
            dataset,
            batch_size=plan["cpu_chunk_batch"],
            shuffle=training,
            drop_last=False,
            **options,
        )

    def __len__(self):
        n = len(self.dataset)
        return n // self.batch_size if self.training else math.ceil(n / self.batch_size)

    def __iter__(self):
        fragments = []
        count = 0
        for fragment in self.inner:
            count += len(fragment["image"])
            fragments.append(fragment)
            assert count <= self.batch_size
            if count == self.batch_size:
                batch = combine(fragments)
                fragments.clear()
                del fragment
                count = 0
                yield batch
                del batch
        if fragments and not self.training:
            batch = combine(fragments)
            fragments.clear()
            yield batch
