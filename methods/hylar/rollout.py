"""Sample text and continuous canvas trajectories for DePO."""

import torch


def sample_tokens(logits, temperature, top_p):
    """Draw from the temperature-scaled nucleus distribution."""
    if temperature <= 0 or not 0 < top_p <= 1:
        raise ValueError("Invalid sampling temperature or top-p")
    sorted_logits, indices = (logits.float() / temperature).sort(
        dim=-1, descending=True
    )
    probabilities = sorted_logits.softmax(dim=-1)
    previous_mass = probabilities.cumsum(dim=-1) - probabilities
    probabilities = probabilities.masked_fill(previous_mass >= top_p, 0)
    choices = torch.multinomial(probabilities, num_samples=1)
    return indices.gather(-1, choices).squeeze(-1)


@torch.no_grad()
def rollout(
    policy,
    input_ids,
    attention_mask,
    pixel_values,
    image_grid_thw,
    *,
    canvas_steps=32,
    max_new_tokens=2048,
    temperature=0.9,
    top_p=0.99,
    pad_token_id,
    eos_token_id,
    sync_finished=False,
    image_group_size=1,
):
    """Generate and retain the hidden state injected at each canvas position.

    Inputs must be left padded, with image patches laid out in batch order.
    The resulting tensors are aligned to the generated response positions.
    For a sharded policy, set ``sync_finished`` on every rank so ranks continue
    decoding padding until all ranks have finished their local responses.
    ``image_group_size`` shares one vision forward across each group of identical
    images; callers must supply identical image patches within each group.
    """
    if canvas_steps < 1 or max_new_tokens < 1:
        raise ValueError("Canvas steps and response length must be positive")
    if sync_finished and not (
        torch.distributed.is_available() and torch.distributed.is_initialized()
    ):
        raise ValueError("Synchronized rollout requires a distributed process group")
    if (pixel_values is None) != (image_grid_thw is None):
        raise ValueError("Image pixels and image grids must be supplied together")
    if (
        input_ids.ndim != 2
        or attention_mask.shape != input_ids.shape
        or not input_ids.shape[0]
        or not input_ids.shape[1]
    ):
        raise ValueError("Input IDs and attention mask must have the same batch shape")
    if (
        not ((attention_mask == 0) | (attention_mask == 1)).all()
        or not attention_mask[:, -1].bool().all()
        or (attention_mask[:, 1:] < attention_mask[:, :-1]).any()
    ):
        raise ValueError("Rollout prompts must be left padded")

    batch = input_ids.shape[0]
    device = input_ids.device
    if image_group_size < 1 or batch % image_group_size:
        raise ValueError("Image group size must divide the rollout batch")
    image_types = (input_ids == policy.config.image_token_id).int()
    if image_grid_thw is not None:
        positions, delta = policy.model.get_rope_index(
            input_ids,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            mm_token_type_ids=image_types,
        )
    else:
        positions = (attention_mask.long().cumsum(-1) - 1).clamp_min(0)
        positions = positions.unsqueeze(0).expand(3, -1, -1)
        delta = torch.zeros(batch, 1, dtype=torch.long, device=device)

    model_training = policy.training
    policy.eval()
    try:
        image_outputs = None
        if image_group_size > 1 and image_grid_thw is not None:
            if image_grid_thw.shape != (batch, 3):
                raise ValueError("Image grids must match the rollout batch")
            grids = image_grid_thw.reshape(-1, image_group_size, 3)
            if not (grids == grids[:, :1]).all():
                raise ValueError("Image grids differ within a shared vision group")
            counts = image_grid_thw.prod(dim=1).tolist()
            offsets = [0]
            for count in counts:
                offsets.append(offsets[-1] + count)
            if offsets[-1] != pixel_values.shape[0]:
                raise ValueError("Image grids do not match flattened pixel patches")
            first = range(0, batch, image_group_size)
            unique_pixels = torch.cat(
                [pixel_values[offsets[index] : offsets[index + 1]] for index in first],
                dim=0,
            )
            image_outputs = policy.get_image_features(
                unique_pixels, image_grid_thw[::image_group_size], return_dict=True
            )
            image_outputs.pooler_output = tuple(
                feature
                for feature in image_outputs.pooler_output
                for _ in range(image_group_size)
            )
        output = policy.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=positions,
            pixel_values=pixel_values if image_outputs is None else None,
            image_grid_thw=image_grid_thw,
            mm_encoder_outputs={"image": image_outputs}
            if image_outputs is not None
            else None,
            mm_token_type_ids=image_types,
            use_cache=True,
        )
        hidden = output.last_hidden_state[:, -1]
        cache = output.past_key_values
        active = torch.zeros(batch, dtype=torch.bool, device=device)
        opening = active.clone()
        finished = active.clone()
        count = torch.zeros(batch, dtype=torch.long, device=device)
        tokens, masks, states, recorded = [], [], [], []

        for step in range(max_new_tokens):
            sampled = sample_tokens(policy.lm_head(hidden), temperature, top_p)
            ending = active & (
                (sampled == policy.config.canvas_end_id) | (count >= canvas_steps)
            )
            continuing = (opening | (active & ~ending)) & ~finished
            emitted = torch.where(continuing, policy.config.canvas_id, sampled)
            emitted = torch.where(ending, policy.config.canvas_end_id, emitted)
            emitted = torch.where(finished, pad_token_id, emitted)
            tokens.append(emitted)
            masks.append(~finished)
            states.append(torch.where(continuing[:, None], hidden, 0).to(torch.float16))
            recorded.append(continuing)
            finished = finished | (emitted == eos_token_id)
            all_finished = finished.all()
            if sync_finished:
                all_finished = all_finished.to(dtype=torch.int32)
                torch.distributed.all_reduce(
                    all_finished, op=torch.distributed.ReduceOp.MIN
                )
            if all_finished or step + 1 == max_new_tokens:
                break

            count = torch.where(continuing, count + 1, 0)
            active = continuing
            opening = (emitted == policy.config.canvas_start_id) & ~active & ~finished
            embeddings = policy.get_input_embeddings()(emitted)
            embeddings = torch.where(active[:, None], hidden, embeddings).unsqueeze(1)
            attention_mask = torch.cat((attention_mask, masks[-1][:, None]), dim=1)
            position = attention_mask.long().sum(-1, keepdim=True) - 1 + delta
            output = policy.model(
                input_ids=emitted[:, None],
                inputs_embeds=embeddings,
                attention_mask=attention_mask,
                position_ids=position.unsqueeze(0).expand(3, -1, -1),
                past_key_values=cache,
                use_cache=True,
            )
            hidden = output.last_hidden_state[:, -1]
            cache = output.past_key_values
        return (
            torch.stack(tokens, 1),
            torch.stack(masks, 1),
            torch.stack(states, 1),
            torch.stack(recorded, 1),
        )
    finally:
        policy.train(model_training)
