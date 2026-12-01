import itertools
import unittest

import torch
from torch.utils.data import RandomSampler

from methods.hylar.data_stream import random_rank_rows


class RandomRankRowsTests(unittest.TestCase):
    def test_partition_and_resume_match_released_sampler_across_epochs(self):
        rows = list(range(10))
        sampler = RandomSampler(rows, generator=torch.Generator().manual_seed(30))
        first = list(sampler)[:8]
        second = list(sampler)[:8]
        streams = [
            random_rank_rows(
                rows, row_count=10, cursor=0, rank=rank, world_size=2, batch_groups=4
            )
            for rank in range(2)
        ]
        for expected in (first[:4], first[4:], second[:4]):
            actual = list(itertools.islice(streams[0], 2)) + list(
                itertools.islice(streams[1], 2)
            )
            self.assertEqual(actual, expected)
        resumed = random_rank_rows(
            rows, row_count=10, cursor=8, rank=0, world_size=2, batch_groups=4
        )
        self.assertEqual(list(itertools.islice(resumed, 2)), second[:2])

    def test_rejects_mismatched_size_and_unaligned_cursor(self):
        for row_count, cursor in ((11, 0), (10, 2)):
            stream = random_rank_rows(
                list(range(10)),
                row_count=row_count,
                cursor=cursor,
                rank=0,
                world_size=2,
                batch_groups=4,
            )
            with self.assertRaisesRegex(ValueError, "Invalid dataset"):
                next(stream)


if __name__ == "__main__":
    unittest.main()
