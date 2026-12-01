import unittest
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from transformers import Qwen2_5_VLConfig

from methods.hylar.model import QwenWithCanvas
from methods.hylar.replay import CanvasReplay
from methods.hylar.rl import depo_objective
from methods.hylar.rl_data import replay_batch
from methods.hylar.rollout import rollout, sample_tokens


def _distributed_rollout(rank, directory):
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
        from torch.distributed.fsdp import fully_shard, register_fsdp_forward_method

        policy = RolloutTests.policy()
        mesh = init_device_mesh("cpu", (2,))
        for layer in policy.model.language_model.layers:
            fully_shard(layer, mesh=mesh)
        model = fully_shard(CanvasReplay(policy), mesh=mesh)
        register_fsdp_forward_method(model, "generate_rollout")
        prompt = torch.tensor([[1, 3, 4]])
        choices = [torch.tensor([x]) for x in ((2, 2, 2) if rank == 0 else (4, 4, 2))]
        with patch("methods.hylar.rollout.sample_tokens", side_effect=choices):
            response, mask, _, _ = model.generate_rollout(
                prompt,
                torch.ones_like(prompt),
                None,
                None,
                max_new_tokens=3,
                pad_token_id=0,
                eos_token_id=2,
                sync_finished=True,
            )
        torch.save((response, mask), Path(directory) / f"rank-{rank}.pt")
    finally:
        torch.distributed.destroy_process_group()


class RolloutTests(unittest.TestCase):
    def test_distributed_rollout_waits_for_all_ranks(self):
        with TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _distributed_rollout, args=(directory,), nprocs=2
            )
            first = torch.load(Path(directory) / "rank-0.pt", weights_only=True)
            second = torch.load(Path(directory) / "rank-1.pt", weights_only=True)
        self.assertEqual(first[0].tolist(), [[2, 0, 0]])
        self.assertEqual(first[1].tolist(), [[True, False, False]])
        self.assertEqual(second[0].tolist(), [[4, 4, 2]])
        self.assertTrue(second[1].all())

    @staticmethod
    def policy():
        config = Qwen2_5_VLConfig(
            text_config={
                "vocab_size": 32,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "bos_token_id": 0,
                "eos_token_id": 2,
                "rope_parameters": {"rope_type": "default", "mrope_section": [2, 1, 1]},
            },
            vision_config={
                "depth": 1,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "out_hidden_size": 32,
                "fullatt_block_indexes": [0],
            },
            image_token_id=30,
        )
        config.canvas_start_id, config.canvas_end_id, config.canvas_id = 27, 28, 29
        return QwenWithCanvas(config).eval()

    def test_rollout_records_canvas_states_that_replay_reproduces(self):
        policy = self.policy()
        config = policy.config
        prompt = torch.tensor([[1, 3, 4]])
        choices = [torch.tensor([x]) for x in (27, 4, 4, 4, 2)]
        with patch("methods.hylar.rollout.sample_tokens", side_effect=choices):
            response, response_mask, states, recorded = rollout(
                policy,
                prompt,
                torch.ones_like(prompt),
                None,
                None,
                canvas_steps=2,
                max_new_tokens=5,
                pad_token_id=0,
                eos_token_id=2,
            )
        self.assertEqual(response.tolist(), [[27, 29, 29, 28, 2]])
        self.assertEqual(recorded.tolist(), [[False, True, True, False, False]])
        self.assertTrue(response_mask.all())
        ids = torch.cat((prompt, response), dim=1)
        mask = ids == config.canvas_id
        latents = torch.cat((torch.zeros(1, 3, 32, dtype=states.dtype), states), dim=1)
        _, hidden = CanvasReplay(policy)(
            ids, torch.ones_like(ids), None, None, mask, latents, 5
        )
        torch.testing.assert_close(
            states[:, 1].float(), hidden[:, 3], atol=0.002, rtol=0.002
        )
        torch.testing.assert_close(
            states[:, 2].float(), hidden[:, 4], atol=0.002, rtol=0.002
        )

    def test_batched_rollouts_feed_a_depo_update_with_finished_padding(self):
        policy = self.policy()
        prompt = torch.tensor([[1, 3, 4], [1, 3, 4]])
        choices = [torch.tensor(x) for x in ([27, 2], [4, 2], [28, 2], [2, 2])]
        with patch("methods.hylar.rollout.sample_tokens", side_effect=choices):
            response, response_mask, states, recorded = rollout(
                policy,
                prompt,
                torch.ones_like(prompt),
                None,
                None,
                canvas_steps=2,
                max_new_tokens=4,
                pad_token_id=0,
                eos_token_id=2,
            )
        self.assertEqual(response.tolist(), [[27, 29, 28, 2], [2, 0, 0, 0]])
        self.assertEqual(
            response_mask.tolist(), [[True] * 4, [True, False, False, False]]
        )
        ids = torch.cat((prompt, response), dim=1)
        attention = torch.cat((torch.ones_like(prompt), response_mask), dim=1)
        states = torch.cat((torch.zeros(2, 3, 32, dtype=states.dtype), states), dim=1)
        replay = CanvasReplay(policy)
        reference = deepcopy(replay)
        loss, metrics = depo_objective(
            replay,
            reference,
            input_ids=ids,
            attention_mask=attention,
            pixel_values=None,
            image_grid_thw=None,
            response_mask=response_mask,
            rollout_latents=states,
            recorded_mask=recorded,
            rewards=torch.tensor([[1.0, 0.0]]),
            accuracy=torch.tensor([[1.0, 0.0]]),
            canvas_start_id=27,
            canvas_end_id=28,
        )
        self.assertEqual(
            metrics, {"valid_groups": 1, "groups": 1, "skipped_latent_sequences": 0}
        )
        weight = policy.model.language_model.layers[0].self_attn.q_proj.weight
        before = weight.detach().clone()
        optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)
        loss.backward()
        gradient = weight.grad
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(gradient.abs().sum().item(), 0)
        self.assertTrue(
            all(parameter.grad is None for parameter in reference.parameters())
        )
        micro_loss, _ = depo_objective(
            replay,
            reference,
            input_ids=ids[1:],
            attention_mask=attention[1:],
            pixel_values=None,
            image_grid_thw=None,
            response_mask=response_mask[1:],
            rollout_latents=states[1:],
            recorded_mask=recorded[1:],
            rewards=torch.tensor([[1.0, 0.0]]),
            accuracy=torch.tensor([[0.0, 0.0]]),
            canvas_start_id=27,
            canvas_end_id=28,
            sequence_indices=torch.tensor([1]),
            prefiltered=True,
        )
        self.assertGreater(micro_loss.item(), 0)
        optimizer.step()
        self.assertFalse(torch.equal(weight, before))
        invalid_recording = recorded.clone()
        invalid_recording[0, 1] = False
        fallback_loss, fallback_metrics = depo_objective(
            replay,
            reference,
            input_ids=ids,
            attention_mask=attention,
            pixel_values=None,
            image_grid_thw=None,
            response_mask=response_mask,
            rollout_latents=states,
            recorded_mask=invalid_recording,
            rewards=torch.tensor([[1.0, 0.0]]),
            accuracy=torch.tensor([[1.0, 0.0]]),
            canvas_start_id=27,
            canvas_end_id=28,
        )
        self.assertTrue(torch.isfinite(fallback_loss))
        self.assertEqual(fallback_metrics["skipped_latent_sequences"], 1)

    def test_multimodal_positions_match_teacher_forced_replay(self):
        policy = self.policy()
        prompt = torch.tensor([[1, 30, 30, 30, 30, 4]])
        pixels = torch.randn(16, 3 * 2 * 14 * 14)
        grid = torch.tensor([[1, 4, 4]])
        choices = [torch.tensor([x]) for x in (27, 4, 28, 2)]
        with patch("methods.hylar.rollout.sample_tokens", side_effect=choices):
            response, response_mask, states, recorded = rollout(
                policy,
                prompt,
                torch.ones_like(prompt),
                pixels,
                grid,
                canvas_steps=2,
                max_new_tokens=4,
                pad_token_id=0,
                eos_token_id=2,
            )
        self.assertEqual(response.tolist(), [[27, 29, 28, 2]])
        batch = replay_batch(
            {
                "input_ids": prompt,
                "attention_mask": torch.ones_like(prompt),
                "pixel_values": pixels,
                "image_grid_thw": grid,
            },
            response,
            response_mask,
            states,
            recorded,
            torch.tensor([0]),
        )
        _, hidden = CanvasReplay(policy)(
            batch["input_ids"],
            batch["attention_mask"],
            batch["pixel_values"],
            batch["image_grid_thw"],
            batch["input_ids"] == 29,
            batch["rollout_latents"],
            batch["response_mask"].shape[1],
        )
        torch.testing.assert_close(
            states[:, 1].float(), hidden[:, prompt.shape[1]], atol=0.002, rtol=0.002
        )

    def test_grouped_vision_forward_matches_individual_images(self):
        policy = self.policy()
        prompt = torch.tensor([[1, 30, 30, 30, 30, 4]] * 2)
        pixels = torch.randn(16, 3 * 2 * 14 * 14).repeat(2, 1)
        grids = torch.tensor([[1, 4, 4]] * 2)
        choices = [torch.tensor([x, x]) for x in (27, 4, 28, 2)]
        outputs = []
        for shared in (1, 2):
            with patch(
                "methods.hylar.rollout.sample_tokens", side_effect=list(choices)
            ):
                outputs.append(
                    rollout(
                        policy,
                        prompt,
                        torch.ones_like(prompt),
                        pixels,
                        grids,
                        canvas_steps=2,
                        max_new_tokens=4,
                        pad_token_id=0,
                        eos_token_id=2,
                        image_group_size=shared,
                    )
                )
        for original, shared in zip(*outputs, strict=True):
            torch.testing.assert_close(original, shared, rtol=1e-5, atol=1e-5)

    def test_nucleus_excludes_tokens_beyond_probability_cutoff(self):
        logits = torch.tensor([[0.6, 0.3, 0.1]] * 20).log()
        self.assertEqual(sample_tokens(logits, 1.0, 0.5).tolist(), [0] * 20)

    def test_rejects_non_left_padded_prompts(self):
        with self.assertRaisesRegex(ValueError, "left padded"):
            rollout(
                None,
                torch.tensor([[1, 0, 3]]),
                torch.tensor([[1, 0, 1]]),
                None,
                None,
                pad_token_id=0,
                eos_token_id=2,
            )


if __name__ == "__main__":
    unittest.main()
