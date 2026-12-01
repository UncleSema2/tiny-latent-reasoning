"""Deterministic, resumable random sampling of distributed RL prompts."""

import torch
from torch.utils.data import RandomSampler


def random_rank_rows(
    dataset, *, row_count, cursor, rank, world_size, batch_groups=64, seed=30
):
    """Yield the rank's contiguous slice of each shuffled global batch.

    Uses the released RandomSampler seed and drops each epoch's incomplete
    global batch. The cursor counts prompts from completed global batches.
    """
    if (
        not isinstance(row_count, int)
        or isinstance(row_count, bool)
        or not isinstance(batch_groups, int)
        or isinstance(batch_groups, bool)
        or batch_groups < 1
        or row_count < batch_groups
        or len(dataset) != row_count
        or not isinstance(world_size, int)
        or isinstance(world_size, bool)
        or world_size < 1
        or batch_groups % world_size
        or not isinstance(rank, int)
        or isinstance(rank, bool)
        or not 0 <= rank < world_size
        or not isinstance(cursor, int)
        or isinstance(cursor, bool)
        or cursor < 0
        or cursor % batch_groups
    ):
        raise ValueError("Invalid dataset size, distributed rank or cursor")
    epoch_size = row_count // batch_groups * batch_groups
    starting_epoch, first_offset = divmod(cursor, epoch_size)
    generator = torch.Generator().manual_seed(seed)
    sampler = RandomSampler(dataset, generator=generator)
    for _ in range(starting_epoch):
        list(sampler)
    offset = first_offset
    per_rank = batch_groups // world_size
    while True:
        order = list(sampler)[:epoch_size]
        for start in range(offset, epoch_size, batch_groups):
            local = start + rank * per_rank
            for index in order[local : local + per_rank]:
                yield dataset[index]
        offset = 0
