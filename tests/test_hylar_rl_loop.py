import threading
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from PIL import Image
from torch import nn

from methods.hylar.checkpoint import load_checkpoint
from methods.hylar.rl_loop import depo_step, train_updates
from methods.hylar.state import TrainingState


class _Tokenizer:
    padding_side = "right"
    pad_token_id = 0
    eos_token_id = 2

    def decode(self, tokens, *, skip_special_tokens):
        return f"<answer>{'A' if tokens[0] == 1 else 'B'}</answer>"


class _Processor:
    def __init__(self):
        self.tokenizer = _Tokenizer()

    def apply_chat_template(self, messages, **kwargs):
        return "prompt"

    def __call__(self, *, text, images, **kwargs):
        count = len(text)
        return {
            "input_ids": torch.ones(count, 1, dtype=torch.long),
            "attention_mask": torch.ones(count, 1, dtype=torch.long),
            "image_grid_thw": torch.ones(count, 3, dtype=torch.long),
            "pixel_values": torch.ones(count, 1),
        }


class _Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.01, 0.02]))
        self.generated = 0
        self.ready = threading.Event()

    def generate_rollout(self, input_ids, *args, **kwargs):
        count = input_ids.shape[0]
        assert count == 2 and kwargs["sync_finished"]
        self.generated += 1
        if self.generated == 2:
            self.ready.set()
        tokens = torch.tensor([[1], [2]])
        return (
            tokens,
            torch.ones_like(tokens),
            torch.zeros(count, 1, 2),
            torch.zeros_like(tokens),
        )

    def forward(self, *, input_ids, response_length, **kwargs):
        scores = input_ids[:, -response_length:].float() * self.weight.sum()
        hidden = self.weight.sum().expand(*input_ids.shape, 2).clone()
        return scores, hidden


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
        from torch.distributed.fsdp import fully_shard, register_fsdp_forward_method

        mesh = init_device_mesh("cpu", (2,))
        policy = fully_shard(_Policy(), mesh=mesh)
        register_fsdp_forward_method(policy, "generate_rollout")
        reference = fully_shard(_Policy(), mesh=mesh)
        optimizer = torch.optim.SGD(policy.parameters(), lr=0.1)
        before = policy.weight.full_tensor().detach().clone()
        answer = SimpleNamespace(
            id="reply",
            model="gpt-5",
            choices=[SimpleNamespace(message=SimpleNamespace(content="no"))],
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: answer))
        )
        image = Image.new("RGB", (320, 320))
        rows = iter([{"question": "q", "answer": "A", "images": [image]}])
        audit = []
        metrics = depo_step(
            policy,
            reference,
            optimizer,
            rows,
            _Processor(),
            grade_answer=lambda prediction, expected: prediction == expected,
            client=client,
            judge_state={},
            canvas_start_id=27,
            canvas_end_id=28,
            device="cpu",
            audit=lambda *item: audit.append(item),
            target_groups=2,
            round_groups=2,
            group_size=2,
            microbatch_size=1,
        )
        assert len(audit) == 1 and metrics["consumed_groups"] == 2
        assert metrics["rounds"] == 1 and metrics["grad_norm"] > 0
        assert not torch.equal(before, policy.weight.full_tensor())
        policy.generated = 0
        policy.ready.clear()

        def delayed_grade(prediction, expected):
            if not policy.ready.wait(timeout=10):
                raise RuntimeError("Judging did not overlap the next generation")
            return prediction == expected

        two_rows = iter([{"question": "q", "answer": "A", "images": [image]}] * 2)
        concurrent = depo_step(
            policy,
            reference,
            optimizer,
            two_rows,
            _Processor(),
            grade_answer=delayed_grade,
            client=client,
            judge_state={},
            canvas_start_id=27,
            canvas_end_id=28,
            device="cpu",
            target_groups=4,
            round_groups=4,
            group_size=2,
            microbatch_size=1,
        )
        assert concurrent["consumed_groups"] == 4
        failing_rows = iter(
            [] if rank == 0 else [{"question": "q", "answer": "A", "images": [image]}]
        )
        try:
            depo_step(
                policy,
                reference,
                optimizer,
                failing_rows,
                _Processor(),
                grade_answer=lambda prediction, expected: prediction == expected,
                client=client,
                judge_state={},
                canvas_start_id=27,
                canvas_end_id=28,
                device="cpu",
                target_groups=2,
                round_groups=2,
                group_size=2,
                microbatch_size=1,
            )
        except RuntimeError as error:
            assert "StopIteration" in str(error)
        else:
            raise AssertionError("All ranks must stop when a dataset shard ends")
        train_state = TrainingState({"dataset": "fixture", "world_size": 2})
        source = [{"question": "q", "answer": "A", "images": [image]}] * 2
        train_updates(
            policy,
            reference,
            optimizer,
            source,
            _Processor(),
            train_state,
            row_count=2,
            total_updates=1,
            checkpoint_dir=directory,
            grade_answer=lambda prediction, expected: prediction == expected,
            client=client,
            canvas_start_id=27,
            canvas_end_id=28,
            device="cpu",
            target_groups=2,
            round_groups=2,
            group_size=2,
            microbatch_size=1,
        )
        assert (train_state.step, train_state.dataset_cursor) == (1, 2)
        recovered = fully_shard(_Policy(), mesh=mesh)
        recovered_optimizer = torch.optim.SGD(recovered.parameters(), lr=0.1)
        recovered_state = TrainingState({"dataset": "fixture", "world_size": 2})
        load_checkpoint(
            Path(directory) / "checkpoint-1",
            recovered,
            recovered_optimizer,
            recovered_state,
        )
        assert recovered_state.state_dict() == train_state.state_dict()
        torch.testing.assert_close(
            recovered.weight.full_tensor(), policy.weight.full_tensor()
        )
        torch.save(metrics, Path(directory) / f"rank-{rank}.pt")
    finally:
        torch.distributed.destroy_process_group()


class DePOStepTests(unittest.TestCase):
    def test_distributed_update_from_generation_through_judging(self):
        with TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(_worker, args=(directory,), nprocs=2)
            outputs = [
                torch.load(Path(directory) / f"rank-{rank}.pt", weights_only=True)
                for rank in range(2)
            ]
        self.assertEqual([output["consumed_groups"] for output in outputs], [2, 2])


if __name__ == "__main__":
    unittest.main()
