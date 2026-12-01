"""Teacher-forced replay of text and recorded canvas states for DePO."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from methods.hylar.depo import replay_log_probs


class CanvasReplay(nn.Module):
    """Re-evaluate rollout actions using a Qwen visual-language policy."""

    def __init__(self, policy, logits_chunk_size=128):
        super().__init__()
        if logits_chunk_size < 1:
            raise ValueError("Logit chunk size must be positive")
        self.policy = policy
        self.logits_chunk_size = logits_chunk_size

    def generate_rollout(self, *args, **kwargs):
        """Generate through the wrapper so sharded root parameters can be gathered.

        Register this method with ``register_fsdp_forward_method`` after applying
        FSDP2 to this wrapper, and synchronize finishing across the same ranks.
        """
        from methods.hylar.rollout import rollout

        return rollout(self.policy, *args, **kwargs)

    def forward(
        self,
        input_ids,
        attention_mask,
        pixel_values,
        image_grid_thw,
        latent_mask,
        rollout_latents,
        response_length,
        temperature=0.9,
    ):
        if not 0 < response_length < input_ids.shape[1] or temperature <= 0:
            raise ValueError("Invalid response length or temperature")
        if latent_mask.shape != input_ids.shape:
            raise ValueError("Latent mask must match input IDs")
        embeddings = self.policy.get_input_embeddings()(input_ids)
        if rollout_latents.shape != embeddings.shape:
            raise ValueError("Recorded latents must match token embeddings")
        embeddings = torch.where(
            latent_mask.bool().unsqueeze(-1),
            rollout_latents.detach().to(embeddings),
            embeddings,
        )
        image_features = (
            self.policy.get_image_features(
                pixel_values, image_grid_thw, return_dict=True
            )
            if pixel_values is not None
            else None
        )
        hidden = self.policy.model(
            input_ids=input_ids,
            inputs_embeds=embeddings,
            attention_mask=attention_mask,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=(input_ids == self.policy.config.image_token_id).int(),
            mm_encoder_outputs={"image": image_features}
            if image_features is not None
            else None,
            use_cache=False,
        ).last_hidden_state

        def token_log_probs(states, labels):
            logits = (self.policy.lm_head(states) / temperature).float()
            return -F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")

        prediction_states = hidden[:, -response_length - 1 : -1]
        targets = input_ids[:, -response_length:]
        pieces = []
        for states, labels in zip(
            prediction_states.split(self.logits_chunk_size, dim=1),
            targets.split(self.logits_chunk_size, dim=1),
            strict=True,
        ):
            if torch.is_grad_enabled():
                pieces.append(
                    checkpoint(token_log_probs, states, labels, use_reentrant=False)
                )
            else:
                pieces.append(token_log_probs(states, labels))
        token_scores = torch.cat(pieces, dim=1)
        scores = replay_log_probs(token_scores, hidden, rollout_latents, latent_mask)
        return scores, hidden
