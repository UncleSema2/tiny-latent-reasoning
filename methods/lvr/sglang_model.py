"""Continuous latent decoding for LVR checkpoints on Qwen2.5-VL."""

import torch
from sglang.srt.model_executor.forward_context import get_req_to_token_pool
from sglang.srt.models.qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration as QwenVL,
)

from methods.lvr.variants import init_variant


class Qwen2_5_VLForConditionalGeneration(QwenVL):
    """Keep SGLang's Qwen vision processor and replace only the decoding step."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        init_variant(self, config)

    def load_weights(self, weights):
        # The base loader packs gate/up projections in the language model.
        # LVR head parameters remain separate, as they are during training.
        extra = {
            name: p
            for name, p in self.named_parameters()
            if name.startswith("lvr_head.") or name == "lvr_latent_end_emb"
        }

        def base_weights():
            for name, tensor in weights:
                if name in extra:
                    with torch.no_grad():
                        extra.pop(name).copy_(tensor)
                else:
                    yield (
                        name.replace("model.language_model.", "model.", 1).replace(
                            "model.visual.", "visual.", 1
                        ),
                        tensor,
                    )

        result = super().load_weights(base_weights())
        if extra:
            raise ValueError(f"Missing LVR weights: {sorted(extra)}")
        return result

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, **kwargs):
        if not getattr(self.config, "lvr_steps", None):
            return super().forward(input_ids, positions, forward_batch, **kwargs)
        slots = forward_batch.req_pool_indices
        if not hasattr(self, "remaining"):
            size = get_req_to_token_pool().size + 1
            self.remaining = input_ids.new_zeros(size)
            self.previous = self.model.embed_tokens.weight.new_zeros(
                size, self.config.hidden_size
            )

        if not forward_batch.forward_mode.is_decode():
            # Re-prefilling generated IDs after KV eviction would lose the
            # continuous inputs, which cannot be reconstructed from those IDs.
            if (input_ids == self.config.lvr_start_id).any():
                raise ValueError(
                    "LVR cannot replay a latent span during prefill. "
                    "Retry the evaluation with a smaller batch size."
                )
            self.remaining[slots] = 0
            return super().forward(input_ids, positions, forward_batch, **kwargs)

        remaining = self.remaining[slots]
        active = remaining > 0
        embeds = torch.where(
            active[:, None], self.previous[slots], self.model.embed_tokens(input_ids)
        )
        hidden = self.model(
            input_ids, forward_batch.mrope_positions, forward_batch, input_embeds=embeds
        )
        if getattr(self.config, "lvr_head", False):
            hidden = torch.where(active[:, None], self.lvr_head(hidden), hidden)
        if getattr(self.config, "latent_end_token", False):
            distance = (
                (self.previous[slots].float() - self.lvr_latent_end_emb.float())
                .square()
                .mean(-1)
            )
        self.previous[slots] = hidden
        remaining = torch.where(
            active,
            remaining - 1,
            (input_ids == self.config.lvr_start_id) * self.config.lvr_steps,
        )
        if getattr(self.config, "latent_end_token", False):
            remaining = remaining.masked_fill(active & (distance < 0.02), 0)
        self.remaining[slots] = remaining
        output = self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)
        # The reference ignores stop tokens until the latent budget is exhausted.
        # During those steps the next embedding comes entirely from hidden.
        scores = output.next_token_logits
        for stop_id in (self.config.eos_token_id, self.config.bos_token_id):
            scores[:, stop_id] = scores[:, stop_id].masked_fill(
                remaining > 0, -torch.inf
            )
        return output


EntryClass = Qwen2_5_VLForConditionalGeneration
