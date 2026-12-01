import math
import unittest

import torch

from methods.hylar.depo import (
    clipped_policy_loss,
    depo_loss,
    filter_format_groups,
    format_reward,
    group_advantages,
    latent_drift,
    latent_log_score,
    latent_positions,
    outcome_reward,
    repetition_score,
    replay_log_probs,
    select_groups,
    select_round_groups,
    valid_groups,
)


class DePOTests(unittest.TestCase):
    def test_format_reward_collapses_latent_vectors_and_requires_structure(self):
        valid = "<think>x</think><|canvas_start|><|canvas|><|canvas|><|canvas_end|><think>y</think><answer>A</answer>"
        self.assertEqual(format_reward(valid), 1.0)
        self.assertEqual(format_reward(valid + "<|im_end|>"), 1.0)
        self.assertEqual(format_reward("<think>x</think><answer>A</answer>"), 0.0)
        self.assertEqual(format_reward(valid + " extra"), 0.0)

    def test_outcome_reward_penalizes_repetition_and_excess_length(self):
        valid = "<think>x</think><|canvas_start|><|canvas_end|><think>y</think><answer>A</answer>"
        self.assertAlmostEqual(outcome_reward(valid, 1, 120, 100)["overall"], 0.98)
        repeated = "<think>" + "same word " * 20 + "</think><answer>A</answer>"
        self.assertGreater(repetition_score(repeated), 0.5)
        result = outcome_reward(repeated, 1, 100, 0)
        self.assertEqual(result["accuracy"], -1.0)
        self.assertAlmostEqual(result["overall"], -0.9)

    def test_group_filter_discards_uniform_accuracy(self):
        accuracy = torch.tensor([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 1, 1]])
        self.assertEqual(valid_groups(accuracy).tolist(), [False, True, False])
        boundary = torch.tensor([[1] + [0] * 9, [1] * 9 + [0]])
        self.assertEqual(valid_groups(boundary).tolist(), [False, False])

    def test_round_selection_uses_all_filtered_fallback_and_caps_batch(self):
        indices, fallback = select_groups(torch.tensor([[0, 0], [1, 0], [1, 1]]), 3)
        self.assertEqual(indices.tolist(), [1])
        self.assertFalse(fallback)
        indices, fallback = select_groups(torch.tensor([[0, 0], [1, 1]]), 1)
        self.assertEqual(indices.tolist(), [0])
        self.assertTrue(fallback)

    def test_format_filter_drops_whole_groups_and_has_all_filtered_fallback(self):
        valid = "<think>x</think><|canvas_start|><|canvas|><|canvas_end|><think>y</think><answer>A</answer>"
        invalid = "<think>x</think><answer>A</answer>"
        responses = [[valid, valid], [valid, invalid], [valid, valid]]
        indices, fallback = filter_format_groups(responses, torch.tensor([0, 1, 2]))
        self.assertEqual(indices.tolist(), [0, 2])
        self.assertFalse(fallback)
        indices, fallback = filter_format_groups(responses, torch.tensor([1]))
        self.assertEqual(indices.tolist(), [1])
        self.assertTrue(fallback)

    def test_round_filters_format_before_limiting_selected_groups(self):
        valid = "<think>x</think><|canvas_start|><|canvas|><|canvas_end|><think>y</think><answer>A</answer>"
        invalid = "<think>x</think><answer>A</answer>"
        indices, fallback = select_round_groups(
            torch.tensor([[1, 0], [1, 0]]),
            [[valid, invalid], [valid, valid]],
            1,
            format_filter=True,
        )
        self.assertEqual(indices.tolist(), [1])
        self.assertEqual(
            fallback, {"accuracy_fallback": False, "format_fallback": False}
        )
        indices, _ = select_round_groups(
            torch.tensor([[1, 0], [1, 0]]), [[valid, invalid], [valid, valid]], 1
        )
        self.assertEqual(indices.tolist(), [0])

    def test_only_completed_canvas_interiors_are_latent_actions(self):
        response = torch.tensor([[9, 5, 6, 6, 7, 5, 6, 7, 5, 6]])
        mask = latent_positions(response, 5, 7)
        self.assertEqual(
            mask.tolist(),
            [[False, False, True, True, False, False, True, False, False, False]],
        )

    def test_group_advantages_use_sample_standard_deviation(self):
        rewards = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
        result = group_advantages(rewards)
        self.assertAlmostEqual(result[0, 0].item(), math.sqrt(0.5), places=5)
        self.assertAlmostEqual(result[0, 1].item(), -math.sqrt(0.5), places=5)
        self.assertEqual(result[1].tolist(), [0.0, 0.0])

    def test_ppo_clipping_dual_clipping_and_mask(self):
        old = torch.zeros(3)
        new = torch.tensor([math.log(2), math.log(4), math.log(9)], requires_grad=True)
        advantages = torch.tensor([1.0, -1.0, 1.0])
        mask = torch.tensor([True, True, False])
        loss = clipped_policy_loss(old, new, advantages, mask, 0.2, 0.2)
        self.assertAlmostEqual(loss.item(), 0.9, places=5)
        loss.backward()
        self.assertEqual(new.grad[2].item(), 0.0)

    def test_released_latent_score_is_unnormalized(self):
        h = torch.tensor([[[2.0, 0.0]]])
        z = torch.tensor([[[3.0, 0.0]]])
        self.assertAlmostEqual(latent_log_score(h, z).item(), 0.06, places=6)
        self.assertAlmostEqual(
            latent_drift(h, z, torch.ones(1, 1)).item(), -0.05, places=6
        )

    def test_latent_kl_skips_sequences_with_mismatched_recordings(self):
        hidden = torch.tensor([[[1.0, 0.0]], [[1.0, 0.0]]], requires_grad=True)
        recorded = torch.tensor([[[0.0, 1.0]], [[0.0, 1.0]]])
        scores = torch.zeros(2, 1)
        mask = torch.ones(2, 1, dtype=torch.bool)
        loss = depo_loss(
            scores,
            scores,
            scores,
            scores,
            mask,
            mask,
            hidden,
            recorded,
            latent_kl_coef=1.0,
            latent_kl_mask=torch.tensor([[False], [True]]),
        )
        loss.backward()
        self.assertEqual(hidden.grad[0].abs().sum().item(), 0)
        self.assertGreater(hidden.grad[1].abs().sum().item(), 0)

    def test_paper_defaults_use_the_published_latent_clip_and_kl_weight(self):
        old = torch.zeros(1, 1)
        current = torch.tensor([[math.log(1.08)]])
        mask = torch.ones(1, 1, dtype=torch.bool)
        latent = torch.zeros(1, 1, 2)
        loss = depo_loss(
            old, current, old, torch.ones_like(old), mask, mask, latent, latent
        )
        self.assertAlmostEqual(loss.item(), -0.5 * 1.05 + 0.005 * 0.01, places=6)

    def test_released_replay_shifts_hidden_positions_into_next_response_token(self):
        hidden = torch.arange(1.0, 8.0).reshape(1, 7, 1).requires_grad_()
        latents = torch.ones_like(hidden, requires_grad=True)
        latent_mask = torch.tensor([[False, False, False, True, True, False, False]])
        scores = replay_log_probs(
            torch.full((1, 4), 10.0), hidden, latents, latent_mask, kappa=1.0
        )
        self.assertEqual(scores.tolist(), [[10.0, 4.0, 5.0, 10.0]])
        scores.sum().backward()
        self.assertEqual(hidden.grad.flatten().tolist(), [0, 0, 0, 1, 1, 0, 0])
        self.assertIsNone(latents.grad)

    def test_objective_excludes_padding_and_differentiates_both_policies(self):
        old = torch.zeros(1, 3)
        logp = torch.zeros(1, 3, requires_grad=True)
        hidden = torch.tensor(
            [[[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]], requires_grad=True
        )
        latent = torch.tensor([[[0.0, 1.0], [0.0, 1.0], [0.0, 1.0]]])
        loss = depo_loss(
            old,
            logp,
            old,
            torch.ones(1, 3),
            torch.tensor([[1, 1, 0]]),
            torch.tensor([[0, 1, 1]]),
            hidden,
            latent,
        )
        loss.backward()
        self.assertLess(logp.grad[0, 0].item(), 0)
        self.assertLess(logp.grad[0, 1].item(), 0)
        self.assertEqual(logp.grad[0, 2].item(), 0)
        self.assertNotEqual(hidden.grad[0, 1, 1].item(), 0)
        self.assertEqual(hidden.grad[0, 2, 1].item(), 0)
