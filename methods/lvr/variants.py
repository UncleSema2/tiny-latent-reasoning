"""Parameters shared by LVR ablation training and decoding."""

import math

import torch
from torch import nn


class GatedHead(nn.Module):
    def __init__(self, width, intermediate):
        super().__init__()
        self.gate_proj = nn.Linear(width, intermediate)
        self.up_proj = nn.Linear(width, intermediate)
        self.down_proj = nn.Linear(intermediate, width)

    def forward(self, hidden):
        return self.down_proj(
            nn.functional.silu(self.gate_proj(hidden)) * self.up_proj(hidden)
        )


def init_variant(model, config):
    text = getattr(config, "text_config", config)
    width = text.hidden_size
    if getattr(config, "lvr_head", False):
        if config.lvr_head_type == "simple":
            # Keep the parameter names used in the released implementation.
            model.lvr_head = nn.Sequential()
            model.lvr_head.add_module("ln_q", nn.LayerNorm(width, eps=1e-6))
            model.lvr_head.add_module(
                "mlp",
                nn.Sequential(
                    nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)
                ),
            )
        elif config.lvr_head_type == "glu":
            model.lvr_head = GatedHead(width, text.intermediate_size)
        else:
            raise ValueError(f"Unknown LVR head: {config.lvr_head_type}")
    if getattr(config, "latent_end_token", False):
        vector = torch.randn(width)
        model.lvr_latent_end_emb = nn.Parameter(
            vector * (math.sqrt(width) / (vector.norm() + 1e-6))
        )
