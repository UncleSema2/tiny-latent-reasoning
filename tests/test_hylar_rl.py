import unittest

import torch
from torch import nn

from methods.hylar.rl import depo_objective, depo_update


class Replay(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.01))

    def forward(self, *, input_ids, response_length, **kwargs):
        scores = input_ids[:, -response_length:].float() * self.weight
        hidden = self.weight.expand(*input_ids.shape, 2)
        return scores, hidden


def microbatch(index):
    ids = torch.tensor([[1, 3 + index * 2, 4 + index * 2]])
    return {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "pixel_values": None,
        "image_grid_thw": None,
        "response_mask": torch.ones(1, 2, dtype=torch.bool),
        "rollout_latents": torch.zeros(1, 3, 2),
        "recorded_mask": torch.zeros(1, 2, dtype=torch.bool),
        "sequence_indices": torch.tensor([index]),
    }


class DePOUpdateTests(unittest.TestCase):
    def test_cached_scores_remain_fixed_after_policy_changes(self):
        policy, reference = Replay(), Replay()
        batch = microbatch(0)
        old = torch.tensor([[0.03, 0.04]], requires_grad=True)
        ref = old.detach().clone()
        with torch.no_grad():
            policy.weight.fill_(0.1)
        kwargs = dict(
            **batch,
            rewards=torch.tensor([[1.0, 0.0]]),
            accuracy=torch.tensor([[1.0, 0.0]]),
            canvas_start_id=27,
            canvas_end_id=28,
            prefiltered=True,
        )
        cached, _ = depo_objective(
            policy, reference, **kwargs, old_logp=old, ref_logp=ref
        )
        fresh, _ = depo_objective(policy, reference, **kwargs)
        self.assertNotEqual(cached.item(), fresh.item())
        cached.backward()
        self.assertIsNone(old.grad)
        self.assertIsNotNone(policy.weight.grad)

    def test_microbatches_accumulate_then_update_once(self):
        policy, reference = Replay(), Replay()
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
        before = policy.weight.detach().clone()
        result = depo_update(
            policy,
            reference,
            optimizer,
            [microbatch(0), microbatch(1)],
            rewards=torch.tensor([[1.0, 0.0]]),
            accuracy=torch.tensor([[1.0, 0.0]]),
            canvas_start_id=27,
            canvas_end_id=28,
        )
        self.assertNotEqual(policy.weight.item(), before.item())
        self.assertGreater(result["grad_norm"], 0)
        self.assertIsNone(reference.weight.grad)

    def test_nonfinite_loss_does_not_update_parameters(self):
        policy, reference = Replay(), Replay()
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
        before = policy.weight.detach().clone()
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            depo_update(
                policy,
                reference,
                optimizer,
                [microbatch(0)],
                rewards=torch.tensor([[float("nan"), 0.0]]),
                accuracy=torch.tensor([[1.0, 0.0]]),
                canvas_start_id=27,
                canvas_end_id=28,
            )
        torch.testing.assert_close(policy.weight, before)
        self.assertIsNone(policy.weight.grad)


if __name__ == "__main__":
    unittest.main()
