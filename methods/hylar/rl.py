"""Compute a DePO update from grouped, recorded trajectories."""

from contextlib import nullcontext

import torch
from torch.distributed.tensor import DTensor

from methods.hylar.depo import (
    depo_loss,
    group_advantages,
    latent_positions,
    valid_groups,
)


def depo_objective(
    policy,
    reference,
    *,
    input_ids,
    attention_mask,
    pixel_values,
    image_grid_thw,
    response_mask,
    rollout_latents,
    recorded_mask,
    rewards,
    accuracy,
    canvas_start_id,
    canvas_end_id,
    temperature=0.9,
    prefiltered=False,
    sequence_indices=None,
    old_logp=None,
    ref_logp=None,
):
    """Score a rollout group with old, reference and current policies.

    Rewards and accuracies have shape ``(groups, rollouts)``. For a microbatch,
    ``sequence_indices`` maps each sequence to a flattened group position.
    Supply scores cached before the first optimizer step when reusing rollouts
    across minibatches. Without cached scores, call before updating the policy.
    Set ``prefiltered`` when groups were selected before distribution, including
    the released all-filtered fallback. Otherwise, filters this local batch.
    Returns ``None`` if filtering removes every selected sequence. Distributed
    processes must receive the same number of selected sequences; otherwise the
    caller must rebalance groups before computing the update.
    """
    if rewards.shape != accuracy.shape or rewards.ndim != 2 or rewards.shape[1] < 2:
        raise ValueError("Rewards and accuracy must have the same grouped shape")
    batch = input_ids.shape[0]
    if not batch or response_mask.shape[0] != batch:
        raise ValueError("The number of response masks must match the sequences")
    if sequence_indices is None:
        if batch != rewards.numel():
            raise ValueError("The number of sequences must match the rollout groups")
        sequence_indices = torch.arange(batch, device=input_ids.device)
    if (
        sequence_indices.shape != (batch,)
        or sequence_indices.dtype != torch.long
        or sequence_indices.device != rewards.device
        or (sequence_indices < 0).any()
        or (sequence_indices >= rewards.numel()).any()
    ):
        raise ValueError("Invalid sequence indices for the rollout groups")
    response_length = response_mask.shape[1]
    if not 0 < response_length < input_ids.shape[1]:
        raise ValueError("Invalid response length")
    valid = (
        torch.ones_like(accuracy[:, 0], dtype=torch.bool)
        if prefiltered
        else valid_groups(accuracy)
    )
    distributed = (
        torch.distributed.is_available() and torch.distributed.is_initialized()
    )
    keep = valid.repeat_interleave(rewards.shape[1])[sequence_indices].unsqueeze(1)
    if distributed:
        local_count = keep.sum().reshape(1)
        counts = [
            torch.zeros_like(local_count)
            for _ in range(torch.distributed.get_world_size())
        ]
        torch.distributed.all_gather(counts, local_count)
        if any(not torch.equal(counts[0], count) for count in counts[1:]):
            raise ValueError("Rebalance selected sequences across distributed ranks")
        if not counts[0].item():
            return None
    elif not keep.any():
        return None
    response_ids = input_ids[:, -response_length:]
    latent = latent_positions(response_ids, canvas_start_id, canvas_end_id)
    mismatch = recorded_mask.shape != latent.shape
    if distributed:
        mismatch_tensor = input_ids.new_tensor(int(mismatch))
        torch.distributed.all_reduce(mismatch_tensor, op=torch.distributed.ReduceOp.MAX)
        mismatch = bool(mismatch_tensor.item())
    if mismatch:
        raise ValueError("Recorded canvas mask must match the response shape")
    invalid = ((recorded_mask.bool() != latent) & keep).any(dim=1)
    replay_latent = latent & ~invalid.unsqueeze(1)
    latent_mask = torch.cat(
        (
            torch.zeros_like(input_ids[:, :-response_length], dtype=torch.bool),
            replay_latent,
        ),
        dim=1,
    )
    kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
        "latent_mask": latent_mask,
        "rollout_latents": rollout_latents,
        "response_length": response_length,
        "temperature": temperature,
    }
    if (old_logp is None) != (ref_logp is None):
        raise ValueError("Old and reference scores must be provided together")
    if old_logp is None:
        training = policy.training
        ref_training = reference.training
        try:
            policy.eval()
            reference.eval()
            with torch.no_grad():
                old_logp, _ = policy(**kwargs)
                ref_logp, _ = reference(**kwargs)
        finally:
            policy.train(training)
            reference.train(ref_training)
    elif old_logp.shape != response_mask.shape or ref_logp.shape != response_mask.shape:
        raise ValueError("Cached scores must match the response mask")
    old_logp, ref_logp = old_logp.detach(), ref_logp.detach()

    logp, hidden = policy(**kwargs)
    advantages = (
        group_advantages(rewards).flatten()[sequence_indices, None].expand_as(logp)
    )
    mask = response_mask.bool() & keep
    loss = depo_loss(
        old_logp,
        logp,
        ref_logp,
        advantages,
        mask,
        latent,
        hidden[:, -response_length:],
        rollout_latents[:, -response_length:],
        latent_kl_mask=replay_latent,
    )
    return loss, {
        "valid_groups": int(valid.sum()),
        "groups": rewards.shape[0],
        "skipped_latent_sequences": int(invalid.sum()),
    }


def depo_update(
    policy,
    reference,
    optimizer,
    microbatches,
    *,
    rewards,
    accuracy,
    canvas_start_id,
    canvas_end_id,
    temperature=0.9,
    max_grad_norm=1.0,
    clip_grad_norm=None,
    device=None,
):
    """Update a policy once from equally sized, already selected microbatches."""
    if not microbatches or max_grad_norm <= 0:
        raise ValueError(
            "An update requires microbatches and a positive gradient limit"
        )
    sizes = [batch["input_ids"].shape[0] for batch in microbatches]
    if not sizes[0] or any(size != sizes[0] for size in sizes):
        raise ValueError("Microbatches must have the same positive size")
    device = (
        torch.device(device) if device is not None else next(policy.parameters()).device
    )
    rewards = rewards.to(device, non_blocking=True)
    accuracy = accuracy.to(device, non_blocking=True)
    distributed = (
        torch.distributed.is_available() and torch.distributed.is_initialized()
    )
    if distributed:
        local_count = rewards.new_tensor(
            [len(microbatches), sizes[0]], dtype=torch.long
        )
        counts = [
            torch.zeros_like(local_count)
            for _ in range(torch.distributed.get_world_size())
        ]
        torch.distributed.all_gather(counts, local_count)
        if any(not torch.equal(counts[0], count) for count in counts[1:]):
            raise ValueError("Rebalance microbatches across distributed ranks")

    optimizer.zero_grad(set_to_none=True)
    losses = []
    skipped = 0
    try:
        for index, batch in enumerate(microbatches):
            batch = {
                key: value.to(device, non_blocking=True)
                if isinstance(value, torch.Tensor)
                else value
                for key, value in batch.items()
            }
            sync = (
                policy.no_sync()
                if index + 1 < len(microbatches) and hasattr(policy, "no_sync")
                else nullcontext()
            )
            with sync:
                result = depo_objective(
                    policy,
                    reference,
                    **batch,
                    rewards=rewards,
                    accuracy=accuracy,
                    canvas_start_id=canvas_start_id,
                    canvas_end_id=canvas_end_id,
                    temperature=temperature,
                    prefiltered=True,
                )
                if result is None:
                    raise ValueError("A selected microbatch has no trajectories")
                loss, metadata = result
                skipped += metadata["skipped_latent_sequences"]
                finite = torch.isfinite(loss.detach()).to(dtype=torch.long)
                if distributed:
                    torch.distributed.all_reduce(
                        finite, op=torch.distributed.ReduceOp.MIN
                    )
                if not finite.item():
                    raise ValueError("Non-finite DePO loss")
                (loss / len(microbatches)).backward()
                losses.append(loss.detach())
        if clip_grad_norm is None:
            norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), max_grad_norm)
        else:
            norm = clip_grad_norm(policy.parameters(), max_grad_norm)
        if isinstance(norm, DTensor):
            norm = norm.full_tensor()
        finite = torch.isfinite(norm).to(dtype=torch.long)
        if distributed:
            torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
        if not finite.item():
            raise ValueError("Non-finite DePO gradient norm")
        optimizer.step()
    except Exception:
        optimizer.zero_grad(set_to_none=True)
        raise
    skipped_tensor = torch.tensor(skipped, device=device, dtype=torch.long)
    mean_loss = torch.stack(losses).mean()
    if distributed:
        torch.distributed.all_reduce(skipped_tensor, op=torch.distributed.ReduceOp.SUM)
        torch.distributed.all_reduce(mean_loss, op=torch.distributed.ReduceOp.SUM)
        mean_loss /= torch.distributed.get_world_size()
    return {
        "loss": mean_loss.item(),
        "grad_norm": norm.item(),
        "skipped_latent_sequences": skipped_tensor.item(),
    }
