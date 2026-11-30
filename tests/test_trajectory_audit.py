import unittest

import torch
import torch.nn.functional as F
from transformers import (
    BatchFeature,
    Qwen2_5_VLConfig,
    Qwen2_5_VLForConditionalGeneration,
)

from methods.lut.audit_trajectory import native_score, random_direction
from methods.lut.lapo import replay, rollout
from methods.lut.teacher import Teacher
from methods.lut.validate_teacher import judge_scores


class TrajectoryReplayTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        config = Qwen2_5_VLConfig(
            text_config={
                "hidden_size": 32,
                "intermediate_size": 48,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "vocab_size": 64,
                "bos_token_id": 1,
                "eos_token_id": 2,
                "rope_parameters": {
                    "rope_type": "default",
                    "rope_theta": 10000,
                    "mrope_section": [2, 3, 3],
                },
            },
            vision_config={
                "depth": 1,
                "hidden_size": 32,
                "num_heads": 4,
                "intermediate_size": 64,
                "out_hidden_size": 32,
                "fullatt_block_indexes": [0],
            },
            image_token_id=55,
            vision_start_token_id=54,
            vision_end_token_id=56,
            attn_implementation="sdpa",
        )
        self.model = Qwen2_5_VLForConditionalGeneration(config).eval()
        self.bounds = [57, 58]
        self.prompt = BatchFeature(
            {
                "input_ids": torch.tensor([[2, 54, 55, 56, 7, 8]]),
                "image_grid_thw": torch.tensor([[1, 2, 2]]),
                "pixel_values": torch.randn(4, 3 * 2 * 14 * 14),
            }
        )

    @torch.inference_mode()
    def test_masked_and_ordinary_forwards_score_the_same_answer_positions(self):
        model, bounds, prompt = self.model, self.bounds, self.prompt
        teacher = Teacher(model, bounds)
        visual = model.get_image_features(prompt.pixel_values, prompt.image_grid_thw)
        for answer in (torch.tensor([[13]]), torch.tensor([[13, 17, 23]])):
            with self.subTest(length=answer.numel()):
                logits, z = teacher(prompt, answer, return_trajectory=True)
                cached_logits, cached_z, layers = teacher(
                    prompt, answer, collect_layers=True
                )
                torch.testing.assert_close(cached_logits, logits)
                torch.testing.assert_close(cached_z, z)
                self.assertEqual(tuple(layers.shape), (2, 8, 32))
                torch.testing.assert_close(layers[-1, :-1], z[0, 1:])
                student = Teacher(model, bounds, bottleneck=False)
                student_logits, student_z, _ = student(
                    prompt, answer, collect_layers=True
                )
                self.assertAlmostEqual(
                    native_score(model, prompt, answer, visual, bounds, student_z),
                    -F.cross_entropy(student_logits[0], answer[0]).item(),
                    places=5,
                )
                self.assertAlmostEqual(
                    native_score(
                        model, prompt, answer, visual, bounds, z, bottleneck=True
                    ),
                    -F.cross_entropy(logits[0], answer[0]).item(),
                    places=5,
                )
                ref = judge_scores(
                    model, bounds, prompt, answer, z, torch.Generator().manual_seed(43)
                )
                control = random_direction(z, 43) * z.norm(dim=-1, keepdim=True)
                for expected, states in zip(ref, (z, control), strict=True):
                    self.assertAlmostEqual(
                        native_score(model, prompt, answer, visual, bounds, states),
                        expected.item(),
                        places=5,
                    )

    def test_lapo_matches_recurrent_logits_and_attention(self):
        model, bounds, prompt = self.model, self.bounds, self.prompt
        model.set_attn_implementation("eager")
        response = torch.tensor([13, 17, 23])
        with torch.no_grad():
            logits, actions = Teacher(model, bounds, bottleneck=False)(
                prompt, response[None], return_trajectory=True
            )
        actions = actions[0]
        answer_positions = torch.tensor([0, 2])
        captured = []
        layers = model.model.language_model.layers
        hook = layers[-1].self_attn.register_forward_hook(
            lambda _, __, output: captured.append(output[1].detach())
        )
        try:
            scored = replay(
                model,
                prompt,
                bounds,
                actions,
                response,
                sigma=2.0,
                temperature=0.9,
                answer_positions=answer_positions,
                attribution_layers=[len(layers) - 1],
            )
        finally:
            hook.remove()
        torch.testing.assert_close(
            scored.text_log_probs,
            (logits[0] / 0.9).log_softmax(-1)[torch.arange(3), response],
        )
        torch.testing.assert_close(
            scored.latent_log_probs, torch.zeros(actions.size(0))
        )
        start = prompt.input_ids.size(1)
        offset = start + actions.size(0) + 2
        reference = captured[0][0, :, answer_positions + offset, start + 1 : offset - 1]
        torch.testing.assert_close(scored.attribution, reference.mean((0, 1)))
        model.set_attn_implementation("sdpa")
        without_full_attention = replay(
            model,
            prompt,
            bounds,
            actions,
            response,
            sigma=2.0,
            temperature=0.9,
            answer_positions=answer_positions,
            attribution_layers=[len(layers) - 1],
        )
        torch.testing.assert_close(
            without_full_attention.attribution, scored.attribution
        )
        self.assertFalse(scored.attribution.requires_grad)
        expected = -2 * (
            1
            + 1.5
            * ((scored.attribution - scored.attribution.mean()) / 0.5)
            .tanh()
            .clamp_min(0)
        )
        torch.testing.assert_close(scored.latent_advantages(-2), expected)

    def test_lapo_replays_sampled_actions_and_text(self):
        model, bounds, prompt = self.model, self.bounds, self.prompt
        token_log_probs = []

        def sample_token(logits):
            token = logits.argmax()
            token_log_probs.append(logits.log_softmax(-1)[token])
            return token

        seed = 314
        trajectory = rollout(
            model,
            prompt,
            bounds,
            steps=8,
            sigma=0.25,
            max_response_tokens=3,
            eos_ids=(),
            generator=torch.Generator().manual_seed(seed),
            sample_token=sample_token,
        )
        scored = replay(model, prompt, bounds, *trajectory, sigma=0.25, temperature=1.0)
        torch.testing.assert_close(scored.text_log_probs, torch.stack(token_log_probs))
        generator = torch.Generator().manual_seed(seed)
        noise = torch.stack(
            [
                torch.randn(action.shape, generator=generator)
                for action in trajectory.actions
            ]
        )
        torch.testing.assert_close(
            scored.latent_log_probs, -0.5 * noise.square().sum(-1)
        )
        (-scored.latent_log_probs.mean() - scored.text_log_probs.mean()).backward()
        self.assertTrue(torch.isfinite(model.lm_head.weight.grad).all())
        gradient = model.model.language_model.layers[0].self_attn.q_proj.weight.grad
        self.assertGreater(gradient.abs().sum().item(), 0)
