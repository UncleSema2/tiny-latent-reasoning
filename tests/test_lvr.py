import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from methods.lvr.sglang_model import Qwen2_5_VLForConditionalGeneration


class FixedStepTests(unittest.TestCase):
    def test_interleaved_requests_keep_independent_budgets_and_embeddings(self):
        def embed(ids):
            return ids.float().unsqueeze(1)

        model = Mock(side_effect=lambda *args, input_embeds: input_embeds + 10)
        model.embed_tokens = embed
        decoder = SimpleNamespace(
            remaining=torch.zeros(3, dtype=torch.long),
            previous=torch.zeros(3, 1),
            config=SimpleNamespace(
                lvr_start_id=5, lvr_steps=2, eos_token_id=1, bos_token_id=2
            ),
            model=model,
            lm_head=Mock(),
            logits_processor=lambda ids, *_: SimpleNamespace(
                next_token_logits=torch.zeros(len(ids), 6)
            ),
        )

        def step(slots, ids):
            batch = SimpleNamespace(
                forward_mode=Mock(is_decode=lambda: True),
                req_pool_indices=torch.tensor(slots),
                mrope_positions=None,
            )
            result = Qwen2_5_VLForConditionalGeneration.forward(
                decoder, torch.tensor(ids), None, batch
            )
            return result.next_token_logits

        scores = step([1, 2], [5, 3])
        self.assertTrue(scores[0, 1:3].isneginf().all())
        self.assertTrue(scores[1].isfinite().all())
        step([2, 1], [5, 4])
        self.assertEqual(decoder.previous.flatten().tolist(), [0, 25, 15])
        scores = step([1, 2], [4, 4])
        self.assertTrue(scores[0].isfinite().all())
        self.assertEqual(decoder.remaining.tolist(), [0, 0, 1])
        step([1, 2], [3, 3])
        self.assertEqual(decoder.previous.flatten().tolist(), [0, 13, 35])

    def test_ablation_feedback_and_learned_end_are_per_request(self):
        def embed(ids):
            return ids.float().unsqueeze(1)

        lm = Mock(side_effect=lambda *args, input_embeds: input_embeds + 1)
        lm.embed_tokens = embed
        decoder = SimpleNamespace(
            remaining=torch.tensor([2, 2]),
            previous=torch.tensor([[3.0], [1.0]]),
            config=SimpleNamespace(
                lvr_start_id=5,
                lvr_steps=4,
                eos_token_id=1,
                bos_token_id=2,
                latent_end_token=True,
                lvr_head=False,
            ),
            lvr_latent_end_emb=torch.tensor([3.0]),
            model=lm,
            lm_head=Mock(),
            logits_processor=lambda ids, *_: SimpleNamespace(
                next_token_logits=torch.zeros(len(ids), 6)
            ),
        )
        batch = SimpleNamespace(
            forward_mode=Mock(is_decode=lambda: True),
            req_pool_indices=torch.tensor([0, 1]),
            mrope_positions=None,
        )
        step = Qwen2_5_VLForConditionalGeneration.forward
        step(decoder, torch.tensor([4, 4]), None, batch)
        self.assertEqual(decoder.remaining.tolist(), [0, 1])
        decoder.config.latent_end_token = False
        decoder.config.lvr_head = True
        decoder.lvr_head = lambda hidden: hidden * 2
        step(decoder, torch.tensor([3, 4]), None, batch)
        self.assertEqual(decoder.previous.flatten().tolist(), [4.0, 6.0])
