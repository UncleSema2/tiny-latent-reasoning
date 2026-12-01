import unittest
from datetime import timedelta
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
from torch import nn
from transformers import Qwen2_5_VLConfig

from methods.hylar.canvas import CanvasCompressor
from methods.hylar.model import QwenWithCanvas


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

        class Vision(nn.Module):
            def forward(self, pixels):
                return SimpleNamespace(last_hidden_state=pixels)

        torch.manual_seed(42)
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
        config.canvas_id, config.canvas_lambda = 29, 0.5
        model = QwenWithCanvas(config)
        model.canvas_vision = Vision()
        model.canvas_compressor = CanvasCompressor(16, 32, tokens=2, heads=2, layers=1)
        mesh = init_device_mesh("cpu", (2,))
        for layer in model.model.language_model.layers:
            fully_shard(layer, mesh=mesh)
        fully_shard(model, mesh=mesh)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        if rank == 0:
            tokens = torch.tensor([[1, 29, 29, 2]])
            labels = torch.tensor([[-100, -100, -100, 2]])
            canvas = torch.randn(1, 4, 16)
        else:
            tokens = torch.tensor([[1, 5, 6, 2]])
            labels = torch.tensor([[-100, 5, 6, 2]])
            canvas = None
        loss = model(
            input_ids=tokens,
            attention_mask=torch.ones_like(tokens),
            labels=labels,
            canvas_pixel_values=canvas,
            pixel_values=None,
            image_grid_thw=None,
        )["loss"]
        loss.backward()
        assert torch.isfinite(loss)
        gradient = model.canvas_compressor.queries.grad.full_tensor()
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        before = model.canvas_compressor.queries.to_local().detach().clone()
        tokens = torch.tensor([[1, 5, 6, 2]])
        loss = model(
            input_ids=tokens,
            attention_mask=torch.ones_like(tokens),
            labels=torch.tensor([[-100, 5, 6, 2]]),
            canvas_pixel_values=None,
            pixel_values=None,
            image_grid_thw=None,
        )["loss"]
        loss.backward()
        assert model.canvas_compressor.queries.grad is None
        optimizer.step()
        torch.testing.assert_close(
            model.canvas_compressor.queries.to_local(), before, rtol=0, atol=0
        )
        torch.distributed.barrier()
    finally:
        torch.distributed.destroy_process_group()


class DistributedSFTTests(unittest.TestCase):
    def test_canvas_and_text_only_ranks_complete_an_update(self):
        with TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(_worker, args=(directory,), nprocs=2)


if __name__ == "__main__":
    unittest.main()
