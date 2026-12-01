import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from PIL import Image
from torch import nn

from methods.hylar.rl import depo_update
from methods.hylar.rl_data import (
    RolloutAccumulator,
    RolloutBatch,
    balance_groups,
    collect_trajectory_groups,
    messages,
    prepare_image,
    prepare_replay_microbatches,
    prompt_token_count,
    replay_batch,
)


class _Replay(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.01, 0.02]))

    def forward(self, *, input_ids, response_length, **kwargs):
        scores = input_ids[:, -response_length:].float() * self.weight.sum()
        hidden = self.weight.sum().expand(*input_ids.shape, 2).clone()
        return scores, hidden


def _balance_worker(rank, directory):
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{directory}/rendezvous",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        group = torch.distributed.new_group(backend="gloo")
        keys = [0, 2, 4, 5, 7] if rank == 0 else [1, 3, 6]
        records = [{"id": key, "state": torch.tensor([key, -key])} for key in keys]
        result = balance_groups(records, group=group)
        torch.save(result, Path(directory) / f"rank-{rank}.pt")
        replay_groups = []
        for item in result:
            key = item["id"]
            replay_groups.append(
                {
                    "id": key,
                    "prompts": {
                        "input_ids": torch.tensor([[1], [1]]),
                        "attention_mask": torch.ones(2, 1, dtype=torch.long),
                        "image_grid_thw": torch.ones(2, 3, dtype=torch.long),
                        "pixel_values": torch.tensor([[key], [key]]),
                    },
                    "responses": torch.tensor([[2, 0], [3, 2]]),
                    "response_mask": torch.tensor([[1, 0], [1, 1]]),
                    "states": torch.zeros(2, 2, 2),
                    "recorded_mask": torch.zeros(2, 2, dtype=torch.bool),
                    "rewards": [key, -key],
                    "accuracy": [1, 0],
                }
            )
        batches, rewards, accuracies = prepare_replay_microbatches(
            replay_groups, 1, group=group
        )
        assert [batch["sequence_indices"].item() for batch in batches] == list(
            range(8 * rank, 8 * rank + 8)
        )
        assert rewards[:, 0].tolist() == list(map(float, range(8)))
        assert accuracies.shape == (8, 2)
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import fully_shard

        mesh = init_device_mesh("cpu", (2,))
        policy = fully_shard(_Replay(), mesh=mesh)
        reference = fully_shard(_Replay(), mesh=mesh)
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
        before = policy.weight.full_tensor().detach().clone()
        result_metrics = depo_update(
            policy,
            reference,
            optimizer,
            batches,
            rewards=rewards,
            accuracy=accuracies,
            canvas_start_id=27,
            canvas_end_id=28,
        )
        assert result_metrics["grad_norm"] > 0
        losses = [None, None]
        torch.distributed.all_gather_object(losses, result_metrics["loss"], group=group)
        assert losses[0] == losses[1]
        assert not torch.equal(before, policy.weight.full_tensor())
        individually_generated = RolloutAccumulator(4, group=group)
        individually_generated.add_groups(replay_groups)
        assert individually_generated.accepted == 4
        assert individually_generated.consumed == 8
        separate_batches, separate_rewards, _ = individually_generated.finish(1)
        assert [batch["sequence_indices"].item() for batch in separate_batches] == list(
            range(4 * rank, 4 * rank + 4)
        )
        assert separate_rewards[:, 0].tolist() == [0, 1, 2, 3]
        accumulator = RolloutAccumulator(4, group=group)
        first_accuracy = (
            torch.tensor([[0, 0], [1, 0]])
            if rank == 0
            else torch.tensor([[1, 1], [0, 1]])
        )
        first_round = [
            dict(item, rewards=score.float(), accuracy=score)
            for item, score in zip(replay_groups[:2], first_accuracy, strict=True)
        ]
        accumulator.add_groups(first_round)
        assert accumulator.accepted == 2 and accumulator.consumed == 4
        second_round = [
            dict(item, rewards=torch.zeros(2), accuracy=torch.zeros(2))
            for item in replay_groups[:2]
        ]
        flags = accumulator.add_groups(second_round)
        assert (
            flags["accuracy_fallback"]
            and accumulator.accepted == 4
            and accumulator.consumed == 8
        )
        collected_batches, grouped_rewards, _ = accumulator.finish(1)
        assert [
            batch["sequence_indices"].item() for batch in collected_batches
        ] == list(range(4 * rank, 4 * rank + 4))
        assert grouped_rewards.shape == (4, 2)
        try:
            balance_groups([{"id": 0}], group=group)
        except ValueError as error:
            assert "unique" in str(error)
        else:
            raise AssertionError("Duplicate IDs must fail on every rank")
    finally:
        torch.distributed.destroy_process_group()


class RolloutBatchTests(unittest.TestCase):
    def test_collection_keeps_selected_groups_and_image_patch_boundaries(self):
        prompts = {
            "input_ids": torch.tensor([[1], [2], [3], [4]]),
            "attention_mask": torch.ones(4, 1, dtype=torch.long),
            "image_grid_thw": torch.tensor(
                [[1, 1, 1], [1, 1, 2], [1, 1, 3], [1, 1, 4]]
            ),
            "pixel_values": torch.arange(10).unsqueeze(1),
        }
        response = torch.tensor([[1, 2, 0], [1, 0, 0], [3, 0, 0], [4, 5, 6]])
        mask = torch.tensor([[1, 1, 0], [1, 0, 0], [1, 0, 0], [1, 1, 1]])
        collected = collect_trajectory_groups(
            prompts,
            response,
            mask,
            torch.zeros(4, 3, 2),
            torch.zeros_like(mask),
            torch.tensor([[1.0, 0.0], [2.0, 3.0]]),
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            torch.tensor([1]),
            [100, 101],
        )
        self.assertEqual(len(collected), 1)
        self.assertEqual(collected[0]["id"], 101)
        self.assertEqual(
            collected[0]["prompts"]["pixel_values"].flatten().tolist(),
            list(range(3, 10)),
        )
        self.assertEqual(collected[0]["responses"].tolist(), [[3, 0, 0], [4, 5, 6]])
        self.assertEqual(collected[0]["rewards"].tolist(), [2.0, 3.0])

    def test_selected_groups_are_balanced_across_processes(self):
        with TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(_balance_worker, args=(directory,), nprocs=2)
            outputs = [
                torch.load(Path(directory) / f"rank-{rank}.pt", weights_only=True)
                for rank in range(2)
            ]
        self.assertEqual(
            [[item["id"] for item in out] for out in outputs],
            [[0, 1, 2, 3], [4, 5, 6, 7]],
        )
        for output in outputs:
            for item in output:
                self.assertEqual(item["state"].tolist(), [item["id"], -item["id"]])

    def test_prompts_repeat_in_groups_and_restore_padding_configuration(self):
        class Processor:
            tokenizer = SimpleNamespace(padding_side="right")

            def apply_chat_template(self, conversation, **kwargs):
                self.assertions.append(conversation)
                return conversation[1]["content"][1]["text"]

            def __call__(self, *, text, images, **kwargs):
                self.observed = (text, images, self.tokenizer.padding_side)
                return {
                    "attention_mask": torch.ones(len(text), 3, dtype=torch.long),
                    "image_grid_thw": torch.tensor([[1, 1, 2], [1, 1, 3]]),
                    "pixel_values": torch.arange(5).unsqueeze(1),
                }

        processor = Processor()
        processor.assertions = []
        image_a = Image.new("RGB", (320, 320), "red")
        image_b = Image.new("RGB", (320, 320), "blue")
        rows = [
            {"question": " first ", "images": [image_a]},
            {"question": "second", "images": [image_b]},
        ]
        batch = RolloutBatch(processor, group_size=2)(rows)
        self.assertEqual(batch["attention_mask"].shape[0], 4)
        self.assertEqual(
            processor.observed,
            (
                [" first", "second"],
                [image_a, image_b],
                "left",
            ),
        )
        self.assertEqual(
            batch["pixel_values"].flatten().tolist(), [0, 1, 0, 1, 2, 3, 4, 2, 3, 4]
        )
        self.assertEqual(processor.tokenizer.padding_side, "right")
        self.assertEqual(
            processor.assertions[0][0]["content"], "\nYou are a helpful assistant.\n"
        )

    def test_area_limits_resize_before_rgb_conversion(self):
        image = Image.new("L", (100, 50))
        resized = prepare_image(image, min_pixels=20000, max_pixels=40000)
        self.assertEqual(resized.size, (200, 100))
        self.assertEqual(resized.mode, "RGB")

    def test_prompt_token_count_includes_all_image_placeholders(self):
        class Processor:
            image_token_id = 30
            image_processor = SimpleNamespace(
                merge_size=2, get_number_of_image_patches=lambda *_: 12
            )
            tokenizer = staticmethod(
                lambda *_args, **_kwargs: {"input_ids": [1, 30, 2]}
            )

            def apply_chat_template(self, *_args, **_kwargs):
                return "prompt"

        row = {"question": "q", "images": [Image.new("RGB", (320, 320))]}
        self.assertEqual(prompt_token_count(row, Processor()), 5)

    def test_rejects_missing_or_ambiguous_image_markers(self):
        with self.assertRaises(ValueError):
            messages({"question": "q", "images": []})
        with self.assertRaises(ValueError):
            messages({"question": "<image> q", "images": ["image"]})

    def test_microbatch_preserves_image_order_and_trims_response_padding(self):
        prompts = {
            "input_ids": torch.tensor([[1, 2], [3, 4], [5, 6]]),
            "attention_mask": torch.ones(3, 2, dtype=torch.long),
            "image_grid_thw": torch.tensor([[1, 2, 2], [1, 1, 2], [1, 1, 3]]),
            "pixel_values": torch.arange(9).unsqueeze(1),
        }
        responses = torch.tensor([[7, 8, 0], [9, 0, 0], [10, 11, 12]])
        mask = torch.tensor([[1, 1, 0], [1, 0, 0], [1, 1, 1]])
        states = torch.arange(18).reshape(3, 3, 2).float()
        recorded = torch.zeros_like(mask, dtype=torch.bool)
        batch = replay_batch(
            prompts, responses, mask, states, recorded, torch.tensor([2, 0])
        )
        self.assertEqual(
            batch["pixel_values"].flatten().tolist(), [6, 7, 8, 0, 1, 2, 3]
        )
        self.assertEqual(
            batch["input_ids"].tolist(), [[5, 6, 10, 11, 12], [1, 2, 7, 8, 0]]
        )
        self.assertEqual(batch["sequence_indices"].tolist(), [2, 0])
        self.assertTrue((batch["rollout_latents"][:, :2] == 0).all())
        single = replay_batch(
            prompts, responses, mask, states, recorded, torch.tensor([1])
        )
        self.assertEqual(single["response_mask"].shape, (1, 1))
        self.assertEqual(single["pixel_values"].flatten().tolist(), [4, 5])


if __name__ == "__main__":
    unittest.main()
