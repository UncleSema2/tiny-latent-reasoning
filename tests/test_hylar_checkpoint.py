import random
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from methods.hylar.checkpoint import load_checkpoint, save_checkpoint
from methods.hylar.optimizer import CompensatedAdamW
from methods.hylar.state import TrainingState


def _update(model, optimizer):
    optimizer.zero_grad()
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()


def _worker(rank, directory):
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{directory}/rendezvous",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        mesh = init_device_mesh("cpu", (2,))
        model = fully_shard(nn.Linear(2, 2), mesh=mesh)
        optimizer = CompensatedAdamW(model.parameters(), lr=1e-3)
        _update(model, optimizer)
        state = TrainingState({"dataset": "abc", "world_size": 2})
        state.step, state.dataset_cursor = 1, 64
        state.judge_state = {"active_model": "judge"}
        random.seed(10 + rank)
        np.random.seed(20 + rank)
        torch.manual_seed(30 + rank)
        checkpoint = Path(directory) / "checkpoint-1"
        save_checkpoint(checkpoint, model, optimizer, state)
        expected_rng = (random.random(), np.random.rand(), torch.rand(3))
        restored = fully_shard(nn.Linear(2, 2), mesh=mesh)
        restored_optimizer = CompensatedAdamW(restored.parameters(), lr=1e-3)
        restored_state = TrainingState({"dataset": "abc", "world_size": 2})
        load_checkpoint(checkpoint, restored, restored_optimizer, restored_state)
        assert restored_state.state_dict() == state.state_dict()
        assert random.random() == expected_rng[0]
        assert np.random.rand() == expected_rng[1]
        torch.testing.assert_close(torch.rand(3), expected_rng[2], rtol=0, atol=0)
        _update(model, optimizer)
        _update(restored, restored_optimizer)
        torch.testing.assert_close(
            model.weight.full_tensor(), restored.weight.full_tensor(), rtol=0, atol=0
        )
        try:
            load_checkpoint(
                checkpoint,
                restored,
                restored_optimizer,
                TrainingState({"dataset": "changed"}),
            )
        except ValueError:
            pass
        else:
            raise AssertionError("A changed recipe must fail")
    finally:
        torch.distributed.destroy_process_group()


class CheckpointTests(unittest.TestCase):
    def test_distributed_checkpoint_restores_exact_next_update(self):
        with TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(_worker, args=(directory,), nprocs=2)
            checkpoint = Path(directory) / "checkpoint-1"
            self.assertTrue((checkpoint / "training.json").is_file())
            self.assertEqual(len(list(Path(directory).glob("*.partial-*"))), 0)


if __name__ == "__main__":
    unittest.main()
