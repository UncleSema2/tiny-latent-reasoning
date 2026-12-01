import random
import unittest
from tempfile import TemporaryDirectory

import torch
from accelerate import Accelerator
from torch import nn

from methods.hylar.state import TrainingState


class TrainingStateTests(unittest.TestCase):
    def test_accelerate_restores_run_state_weights_and_random_generators(self):
        accelerator = Accelerator(cpu=True)
        model = nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        model, optimizer = accelerator.prepare(model, optimizer)
        state = TrainingState({"dataset": "abc", "world_size": 1})
        state.step, state.dataset_cursor = 3, 64
        state.judge_state = {"active_model": "example"}
        accelerator.register_for_checkpointing(state)
        random.seed(17)
        torch.manual_seed(19)
        with TemporaryDirectory() as output:
            accelerator.save_state(output)
            expected_random = random.random()
            expected_tensor = torch.rand(3)
            expected_weight = model.weight.detach().clone()
            state.step = 99
            state.judge_state.clear()
            with torch.no_grad():
                model.weight.add_(1)
            accelerator.load_state(output)
            self.assertEqual((state.step, state.dataset_cursor), (3, 64))
            self.assertEqual(state.judge_state, {"active_model": "example"})
            self.assertEqual(random.random(), expected_random)
            torch.testing.assert_close(torch.rand(3), expected_tensor)
            torch.testing.assert_close(model.weight, expected_weight)

    def test_rejects_changed_recipe(self):
        original = TrainingState({"dataset": "a"})
        restored = TrainingState({"dataset": "b"})
        with self.assertRaisesRegex(ValueError, "recipe"):
            restored.load_state_dict(original.state_dict())


if __name__ == "__main__":
    unittest.main()
