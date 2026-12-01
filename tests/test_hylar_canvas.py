import unittest

import torch

from methods.hylar.canvas import CanvasCompressor, canvas_loss


class CanvasCompressorTests(unittest.TestCase):
    def test_loss_uses_only_preceding_states_and_canvas_targets(self):
        hidden = torch.tensor([[[1.0], [4.0], [7.0], [10.0]]], requires_grad=True)
        embeddings = torch.tensor([[[0.0], [2.0], [6.0], [100.0]]], requires_grad=True)
        mask = torch.tensor([[False, True, True, False]])
        loss = canvas_loss(hidden, embeddings, mask)
        self.assertEqual(loss.item(), 2.5)
        loss.backward()
        self.assertEqual(hidden.grad.flatten().tolist(), [-1.0, -2.0, 0.0, 0.0])
        self.assertEqual(embeddings.grad.flatten().tolist(), [0.0, 1.0, 2.0, 0.0])

    def test_canvas_depends_on_each_image_and_trains(self):
        torch.manual_seed(0)
        model = CanvasCompressor(width=16, hidden_size=12, tokens=8, heads=4, layers=2)
        patches = torch.randn(2, 9, 16)
        result = model(patches)
        self.assertEqual(result.shape, (2, 8, 12))
        self.assertFalse(torch.allclose(result[0], result[1]))
        result.square().mean().backward()
        self.assertGreater(model.queries.grad.abs().sum().item(), 0)
        self.assertGreater(model.projection.weight.grad.abs().sum().item(), 0)
