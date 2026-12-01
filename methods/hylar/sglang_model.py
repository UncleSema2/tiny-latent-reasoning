"""Autoregressive canvas decoding for HyLaR checkpoints."""

import torch
from sglang.srt.model_executor.forward_context import get_req_to_token_pool
from sglang.srt.models.qwen2_5_vl import (
    Qwen2_5_VLForConditionalGeneration as QwenVL,
)


class Qwen2_5_VLForConditionalGeneration(QwenVL):
    def load_weights(self, weights):
        # Training-only vision targets are not needed during generation.
        return super().load_weights(
            (
                name.replace("model.language_model.", "model.", 1).replace(
                    "model.visual.", "visual.", 1
                ),
                tensor,
            )
            for name, tensor in weights
            if not name.startswith(("canvas_vision.", "canvas_compressor."))
        )

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, **kwargs):
        slots = forward_batch.req_pool_indices
        if not hasattr(self, "remaining"):
            size = get_req_to_token_pool().size + 1
            self.remaining = input_ids.new_zeros(size)
            self.previous = self.model.embed_tokens.weight.new_zeros(
                size, self.model.embed_tokens.weight.shape[-1]
            )

        if not forward_batch.forward_mode.is_decode():
            if (
                (input_ids == self.config.canvas_start_id)
                | (input_ids == self.config.canvas_id)
            ).any():
                raise ValueError(
                    "Cannot replay continuous canvas states after KV eviction"
                )
            self.remaining[slots] = 0
            return super().forward(input_ids, positions, forward_batch, **kwargs)

        remaining = self.remaining[slots]
        active = remaining > 0
        opening = (input_ids == self.config.canvas_start_id) & ~active
        embeds = torch.where(
            active[:, None], self.previous[slots], self.model.embed_tokens(input_ids)
        )
        hidden = self.model(
            input_ids, forward_batch.mrope_positions, forward_batch, input_embeds=embeds
        )
        self.previous[slots] = hidden
        output = self.logits_processor(input_ids, hidden, self.lm_head, forward_batch)
        scores = output.next_token_logits
        predicted_end = scores.argmax(dim=-1) == self.config.canvas_end_id
        remaining = torch.where(
            active, remaining - 1, opening * self.config.hylar_steps
        )
        ending = (active | opening) & (predicted_end | (active & (remaining <= 0)))
        continuing = (active | opening) & ~ending
        self.remaining[slots] = torch.where(ending, 0, remaining)
        forced = continuing | ending
        token = torch.where(ending, self.config.canvas_end_id, self.config.canvas_id)
        scores.masked_fill_(forced[:, None], -torch.inf)
        scores.scatter_(
            1,
            token[:, None],
            torch.where(forced[:, None], 0.0, scores.gather(1, token[:, None])),
        )
        return output


EntryClass = Qwen2_5_VLForConditionalGeneration
