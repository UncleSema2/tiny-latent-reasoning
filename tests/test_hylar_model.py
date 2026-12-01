import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from methods.hylar.model import QwenWithCanvas


class CanvasForwardTests(unittest.TestCase):
    def test_text_only_example_keeps_zero_compressor_gradients(self):
        from methods.hylar.canvas import CanvasCompressor

        embedding = nn.Embedding(8, 2)
        compressor = CanvasCompressor(4, 2, tokens=2, heads=2, layers=1)
        decoder = SimpleNamespace(
            config=SimpleNamespace(canvas_id=3, image_token_id=4, canvas_lambda=0.5),
            get_input_embeddings=lambda: embedding,
            canvas_compressor=compressor,
            model=lambda **kwargs: SimpleNamespace(
                last_hidden_state=kwargs["inputs_embeds"]
            ),
            lm_head=nn.Linear(2, 8),
        )
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=2),
            patch(
                "torch.distributed.all_reduce",
                side_effect=lambda value, **kw: value.fill_(1),
            ),
        ):
            result = QwenWithCanvas.forward(
                decoder,
                torch.tensor([[1, 2]]),
                torch.ones(1, 2),
                None,
                None,
                torch.tensor([[-100, 2]]),
                None,
            )
        result["loss"].backward()
        for parameter in compressor.parameters():
            self.assertIsNotNone(parameter.grad)
            self.assertEqual(parameter.grad.abs().max().item(), 0)
        compressor.zero_grad(set_to_none=True)
        result = QwenWithCanvas.forward(
            decoder,
            torch.tensor([[1, 2]]),
            torch.ones(1, 2),
            None,
            None,
            torch.tensor([[-100, 2]]),
            None,
        )
        result["loss"].backward()
        self.assertTrue(
            all(parameter.grad is None for parameter in compressor.parameters())
        )

    def test_text_only_question_with_reasoning_image(self):
        compressor = nn.Linear(2, 2)
        embedding = nn.Embedding(8, 2)
        decoder = SimpleNamespace(
            config=SimpleNamespace(canvas_id=3, image_token_id=4, canvas_lambda=0.5),
            get_input_embeddings=lambda: embedding,
            get_image_features=lambda *args, **kwargs: self.fail("No input image"),
            canvas_vision=lambda pixels: SimpleNamespace(last_hidden_state=pixels),
            canvas_compressor=compressor,
            model=lambda **kwargs: SimpleNamespace(
                last_hidden_state=kwargs["inputs_embeds"]
            ),
            lm_head=nn.Linear(2, 8),
        )
        result = QwenWithCanvas.forward(
            decoder,
            torch.tensor([[1, 3, 2]]),
            torch.ones(1, 3),
            None,
            None,
            torch.tensor([[-100, -100, 2]]),
            torch.ones(1, 1, 2),
        )
        self.assertTrue(torch.isfinite(result["loss"]))

    def test_forward_replaces_canvas_embeddings_and_trains_compressor(self):
        embedding = nn.Embedding(8, 2)
        compressor = nn.Linear(2, 2)
        vision = nn.Linear(2, 2)
        observed = {}

        def backbone(**kwargs):
            observed["embeddings"] = kwargs["inputs_embeds"]
            return SimpleNamespace(last_hidden_state=kwargs["inputs_embeds"] * 2)

        decoder = SimpleNamespace(
            config=SimpleNamespace(canvas_id=3, image_token_id=4, canvas_lambda=0.5),
            get_input_embeddings=lambda: embedding,
            get_image_features=lambda *args, **kwargs: object(),
            canvas_vision=lambda pixels: SimpleNamespace(
                last_hidden_state=vision(pixels)
            ),
            canvas_compressor=compressor,
            model=backbone,
            lm_head=nn.Linear(2, 8),
        )
        result = QwenWithCanvas.forward(
            decoder,
            input_ids=torch.tensor([[4, 1, 3, 2]]),
            attention_mask=torch.ones(1, 4),
            pixel_values=torch.zeros(1, 2),
            image_grid_thw=torch.ones(1, 3),
            labels=torch.tensor([[-100, -100, -100, 2]]),
            canvas_pixel_values=torch.ones(1, 1, 2),
        )
        self.assertFalse(torch.equal(observed["embeddings"][0, 2], embedding.weight[3]))
        result["loss"].backward()
        self.assertGreater(compressor.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(vision.weight.grad)

    def test_canvas_token_requires_image(self):
        decoder = SimpleNamespace(
            config=SimpleNamespace(canvas_id=3),
            get_input_embeddings=lambda: nn.Embedding(8, 2),
            get_image_features=lambda *args, **kwargs: object(),
        )
        with self.assertRaisesRegex(ValueError, "require intermediate images"):
            QwenWithCanvas.forward(
                decoder,
                torch.tensor([[3]]),
                torch.ones(1, 1),
                torch.zeros(1, 2),
                torch.ones(1, 3),
                torch.tensor([[-100]]),
                None,
            )

    def test_real_qwen_forward_on_text_and_canvas(self):
        from transformers import Qwen2_5_VLConfig

        from methods.hylar.canvas import CanvasCompressor

        config = Qwen2_5_VLConfig(
            text_config={
                "vocab_size": 32,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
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
        config.canvas_id = 29
        config.canvas_lambda = 0.5
        model = QwenWithCanvas(config)

        class Vision(nn.Module):
            def forward(self, pixels):
                return SimpleNamespace(last_hidden_state=pixels)

        model.canvas_vision = Vision()
        model.canvas_compressor = CanvasCompressor(16, 32, tokens=2, heads=2, layers=1)
        result = model(
            input_ids=torch.tensor([[1, 29, 29, 2]]),
            attention_mask=torch.ones(1, 4),
            pixel_values=None,
            image_grid_thw=None,
            labels=torch.tensor([[-100, -100, -100, 2]]),
            canvas_pixel_values=torch.randn(1, 4, 16),
        )
        result["loss"].backward()
        self.assertTrue(torch.isfinite(result["loss"]))
        self.assertGreater(model.canvas_compressor.queries.grad.abs().sum().item(), 0)
