import copy
import unittest

import torch

from methods.hylar.optimizer import CompensatedAdamW


class CompensatedAdamWTests(unittest.TestCase):
    def test_accumulates_updates_below_bf16_resolution(self):
        weight = torch.nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
        optimizer = CompensatedAdamW([weight], lr=1e-4, weight_decay=0)
        for _ in range(100):
            weight.grad = torch.ones_like(weight)
            optimizer.step()
        self.assertLess(weight.item(), 0.995)

    def test_optimizer_state_restores_the_next_update(self):
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                self.check_restore(dtype)

    def check_restore(self, dtype):
        first = torch.nn.Parameter(torch.tensor([0.75], dtype=dtype))
        optimizer = CompensatedAdamW([first], lr=1e-4)
        for _ in range(7):
            first.grad = torch.ones_like(first)
            optimizer.step()
        second = torch.nn.Parameter(first.detach().clone())
        restored = CompensatedAdamW([second], lr=1e-4)
        restored.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        self.assertEqual(restored.state[second]["exp_avg"].dtype, torch.bfloat16)
        first.grad = torch.ones_like(first)
        second.grad = torch.ones_like(second)
        optimizer.step()
        restored.step()
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        torch.testing.assert_close(
            optimizer.state[first]["compensation"],
            restored.state[second]["compensation"],
            rtol=0,
            atol=0,
        )


if __name__ == "__main__":
    unittest.main()
