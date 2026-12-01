import unittest

import torch
from torch.nn import functional as F
from transformers import Qwen2_5_VLConfig

from methods.hylar.model import QwenWithCanvas
from methods.hylar.replay import CanvasReplay


class CanvasReplayTests(unittest.TestCase):
    def test_recorded_states_are_replayed_and_receive_no_gradient(self):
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
        policy = QwenWithCanvas(config)
        replay = CanvasReplay(policy, logits_chunk_size=2)
        ids = torch.tensor([[1, 2, 27, 29, 29, 28, 3]])
        mask = ids == 29
        latents = torch.randn(1, 7, 32, requires_grad=True)
        scores, hidden = replay(ids, torch.ones_like(ids), None, None, mask, latents, 5)
        logits = policy.lm_head(hidden[:, 1:6]).float() / 0.9
        expected = -F.cross_entropy(
            logits.transpose(1, 2), ids[:, 2:], reduction="none"
        )
        expected[:, 2:4] = 0.01 * (hidden[:, 3:5] * latents[:, 3:5]).sum(-1)
        torch.testing.assert_close(scores, expected)
        scores.sum().backward()
        self.assertIsNone(latents.grad)
        self.assertGreater(
            policy.model.language_model.layers[0]
            .self_attn.q_proj.weight.grad.abs()
            .sum()
            .item(),
            0,
        )


if __name__ == "__main__":
    unittest.main()
