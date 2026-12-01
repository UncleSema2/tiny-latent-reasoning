import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from methods.hylar.sglang_model import Qwen2_5_VLForConditionalGeneration, QwenVL


class CanvasDecodingTests(unittest.TestCase):
    def test_training_only_weights_are_excluded_from_generation(self):
        model = object.__new__(Qwen2_5_VLForConditionalGeneration)
        weights = [
            ("model.language_model.embed_tokens.weight", 1),
            ("model.visual.patch.weight", 2),
            ("canvas_vision.encoder.weight", 3),
            ("canvas_compressor.queries", 4),
        ]
        with patch.object(QwenVL, "load_weights", lambda self, values: list(values)):
            loaded = model.load_weights(weights)
        self.assertEqual(
            loaded, [("model.embed_tokens.weight", 1), ("visual.patch.weight", 2)]
        )

    def test_interleaved_spans_stop_early_or_at_budget(self):
        model = Mock(side_effect=lambda *args, input_embeds: input_embeds + 10)
        model.embed_tokens = lambda ids: ids.float().unsqueeze(1)
        predicted = torch.tensor([3, 3])

        def logits(ids, *_):
            scores = torch.zeros(len(ids), 8)
            scores.scatter_(1, predicted[: len(ids), None], 1)
            return SimpleNamespace(next_token_logits=scores)

        decoder = SimpleNamespace(
            remaining=torch.zeros(3, dtype=torch.long),
            previous=torch.zeros(3, 1),
            config=SimpleNamespace(
                canvas_start_id=5, canvas_id=6, canvas_end_id=7, hylar_steps=2
            ),
            model=model,
            lm_head=Mock(),
            logits_processor=logits,
        )

        def step(slots, ids):
            batch = SimpleNamespace(
                forward_mode=Mock(is_decode=lambda: True),
                req_pool_indices=torch.tensor(slots),
                mrope_positions=None,
            )
            return (
                Qwen2_5_VLForConditionalGeneration.forward(
                    decoder, torch.tensor(ids), None, batch
                )
                .next_token_logits.argmax(-1)
                .tolist()
            )

        self.assertEqual(step([1, 2], [5, 3]), [6, 3])
        self.assertEqual(decoder.remaining.tolist(), [0, 2, 0])
        self.assertEqual(step([2, 1], [5, 6]), [6, 6])
        self.assertEqual(decoder.previous.flatten().tolist(), [0, 25, 15])
        predicted[:] = torch.tensor([3, 7])
        self.assertEqual(step([1, 2], [6, 6]), [7, 7])
        self.assertEqual(decoder.remaining.tolist(), [0, 0, 0])
        predicted[:] = 3
        self.assertEqual(step([1, 2], [7, 7]), [3, 3])
        self.assertEqual(decoder.previous.flatten().tolist(), [0, 17, 17])

    def test_end_can_be_predicted_immediately_after_start(self):
        decoder = SimpleNamespace(
            remaining=torch.zeros(2, dtype=torch.long),
            previous=torch.zeros(2, 1),
            config=SimpleNamespace(
                canvas_start_id=5, canvas_id=6, canvas_end_id=7, hylar_steps=2
            ),
            model=Mock(return_value=torch.tensor([[2.0]])),
            lm_head=Mock(),
            logits_processor=lambda *_: SimpleNamespace(
                next_token_logits=torch.tensor([[0.0] * 7 + [1.0]])
            ),
        )
        decoder.model.embed_tokens = lambda ids: ids.float().unsqueeze(1)
        batch = SimpleNamespace(
            forward_mode=Mock(is_decode=lambda: True),
            req_pool_indices=torch.tensor([1]),
            mrope_positions=None,
        )
        result = Qwen2_5_VLForConditionalGeneration.forward(
            decoder, torch.tensor([5]), None, batch
        )
        self.assertEqual(result.next_token_logits.argmax(-1).item(), 7)
        self.assertEqual(decoder.remaining[1].item(), 0)
