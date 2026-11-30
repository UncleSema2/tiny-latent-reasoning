"""Replay sampled latent actions and assign credit as in LUT Section 3.3."""

import math
from contextlib import ExitStack
from functools import partial
from typing import NamedTuple

import torch
import torch.nn.functional as F
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    apply_rotary_pos_emb,
    repeat_kv,
)


class Replay(NamedTuple):
    text_log_probs: torch.Tensor
    latent_log_probs: torch.Tensor
    attribution: torch.Tensor | None

    def latent_advantages(self, sequence_advantage):
        if self.attribution is None:
            raise ValueError("Replay with answer attention before assigning credit")
        centered = self.attribution - self.attribution.mean()
        gate = 1 + 1.5 * torch.tanh(centered / 0.5).clamp_min(0)
        return gate * sequence_advantage


class Trajectory(NamedTuple):
    actions: torch.Tensor
    response: torch.Tensor


def trajectory_inputs(model, prompt, boundaries, steps, response):
    start, end = boundaries
    prefix = prompt["input_ids"]
    ids = torch.cat(
        [prefix, prefix.new_tensor([[start] * (steps + 1) + [end]]), response[None]],
        dim=1,
    )
    image_mask = ids == model.config.image_token_id
    grids = prompt["image_grid_thw"]
    position_ids, _ = model.model.get_rope_index(ids, image_mask.int(), grids)
    visual = model.get_image_features(prompt["pixel_values"], grids).pooler_output
    embeddings = model.get_input_embeddings()(ids).masked_scatter(
        image_mask[..., None], torch.cat(visual).to(model.dtype)
    )
    return embeddings, position_ids


@torch.no_grad()
def rollout(
    model,
    prompt,
    boundaries,
    *,
    steps,
    sigma,
    generator,
    sample_token,
    max_response_tokens,
    eos_ids,
):
    """Sample Gaussian latent inputs and decode the response with a supplied sampler."""
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    if steps < 1 or max_response_tokens < 1:
        raise ValueError("Rollout must generate at least one latent and one text token")
    empty = prompt["input_ids"].new_empty(0)
    embeddings, positions = trajectory_inputs(model, prompt, boundaries, steps, empty)
    prefix_end = prompt["input_ids"].size(1) + 1
    decoder = model.model.language_model

    def decode(embeds, position_ids, cache=None):
        return decoder(
            inputs_embeds=embeds,
            position_ids=position_ids,
            past_key_values=cache,
            use_cache=True,
        )

    output = decode(embeddings[:, :prefix_end], positions[..., :prefix_end])
    actions = []
    for index in range(prefix_end, prefix_end + steps):
        mean = output.last_hidden_state[:, -1:]
        noise = torch.randn(mean.shape, device=mean.device, generator=generator)
        action = (mean.float() + sigma * noise).to(mean.dtype)
        actions.append(action[0, 0])
        output = decode(
            action, positions[..., index : index + 1], output.past_key_values
        )
    output = decode(embeddings[:, -1:], positions[..., -1:], output.past_key_values)

    response = []
    for index in range(1, max_response_tokens + 1):
        logits = model.lm_head(output.last_hidden_state[0, -1]).float()
        token = sample_token(logits).reshape(())
        response.append(token)
        if token.item() in eos_ids or index == max_response_tokens:
            break
        output = decode(
            model.get_input_embeddings()(token.view(1, 1)),
            positions[..., -1:] + index,
            output.past_key_values,
        )
    return Trajectory(torch.stack(actions), torch.stack(response))


@torch.no_grad()
def answer_attention(answer_positions, latent_positions, values, module, args, kwargs):
    hidden = kwargs["hidden_states"]
    shape = (*hidden.shape[:2], -1, module.head_dim)
    queries = module.q_proj(hidden).view(shape).transpose(1, 2)
    keys = module.k_proj(hidden).view(shape).transpose(1, 2)
    queries, keys = apply_rotary_pos_emb(queries, keys, *kwargs["position_embeddings"])
    keys = repeat_kv(keys, module.num_key_value_groups)
    logits = (
        queries[0, :, answer_positions] @ keys[0].transpose(-2, -1)
    ) * module.scaling
    mask = kwargs["attention_mask"]
    if mask is None:
        positions = torch.arange(hidden.size(1), device=hidden.device)
        logits.masked_fill_(positions > answer_positions[:, None], -torch.inf)
    else:
        mask = mask[0, :, answer_positions, : hidden.size(1)]
        if mask.dtype == torch.bool:
            logits.masked_fill_(~mask, -torch.inf)
        else:
            logits = logits + mask
    weights = logits.float().softmax(-1)
    values.append(weights[..., latent_positions].mean(dim=(0, 1)))


def replay(
    model,
    prompt,
    boundaries,
    actions,
    response,
    *,
    sigma,
    temperature,
    answer_positions=None,
    attribution_layers=(),
):
    """Score one unpadded rollout using the recorded latent inputs.

    `actions` contains one vector per latent step. `answer_positions` indexes
    answer content in `response`, skipping markers and the chat terminator.
    The caller supplies the Gaussian scale, text temperature and layer indices.
    """
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if bool(attribution_layers) != (answer_positions is not None):
        raise ValueError("Attribution requires both answer positions and layers")
    if answer_positions is not None and answer_positions.numel() == 0:
        raise ValueError("Attribution requires at least one answer-content token")

    prefix = prompt["input_ids"]
    steps = actions.size(0)
    start_position = prefix.size(1)
    answer_offset = start_position + steps + 2
    embeddings, position_ids = trajectory_inputs(
        model, prompt, boundaries, steps, response
    )
    embeddings[:, start_position + 1 : answer_offset - 1] = actions.detach()

    decoder = model.model.language_model
    values = []
    with ExitStack() as hooks:
        if attribution_layers:
            latent_positions = torch.arange(
                start_position + 1, answer_offset - 1, device=prefix.device
            )
            capture = partial(
                answer_attention,
                answer_positions + answer_offset,
                latent_positions,
                values,
            )
            for layer in attribution_layers:
                handle = decoder.layers[layer].self_attn.register_forward_pre_hook(
                    capture, with_kwargs=True
                )
                hooks.callback(handle.remove)
        hidden = decoder(
            inputs_embeds=embeddings, position_ids=position_ids, use_cache=False
        ).last_hidden_state[0]

    means = hidden[start_position : start_position + steps]
    residual = actions.detach().float() - means.float()
    latent_log_probs = -0.5 * residual.square().sum(-1) / sigma**2
    logits = model.lm_head(hidden[answer_offset - 1 : -1]).float() / temperature
    text_log_probs = F.log_softmax(logits, dim=-1).gather(-1, response[:, None])[:, 0]
    attribution = torch.stack(values).mean(dim=0) if values else None
    return Replay(text_log_probs, latent_log_probs, attribution)
