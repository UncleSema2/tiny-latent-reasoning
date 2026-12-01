"""Visual canvas compression for HyLaR cold-start training."""

import torch
from torch import nn
from torch.nn import functional as F


def canvas_loss(hidden_states, input_embeddings, canvas_mask):
    """Predict each canvas embedding from the preceding hidden state."""
    targets = canvas_mask[:, 1:].bool()
    if not targets.any():
        return hidden_states.sum() * 0
    return F.mse_loss(hidden_states[:, :-1][targets], input_embeddings[:, 1:][targets])


class CanvasCompressor(nn.Module):
    """Extract a fixed number of visual features with learned queries."""

    def __init__(self, width, hidden_size, tokens=8, heads=8, layers=2):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(tokens, width) * 0.02)
        self.layers = nn.ModuleList(
            nn.TransformerDecoderLayer(
                d_model=width,
                nhead=heads,
                dim_feedforward=4 * width,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(width)
        self.projection = nn.Linear(width, hidden_size)

    def forward(self, patches):
        queries = self.queries.unsqueeze(0).expand(patches.shape[0], -1, -1)
        for layer in self.layers:
            queries = layer(queries, patches)
        return self.projection(self.norm(queries))
