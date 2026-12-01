"""Run distributed HyLaR DePO updates from streamed prompts."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch

from methods.hylar.checkpoint import save_checkpoint
from methods.hylar.data_stream import random_rank_rows
from methods.hylar.judge import score_rollouts
from methods.hylar.rl import depo_update
from methods.hylar.rl_data import (
    RolloutAccumulator,
    RolloutBatch,
    collect_trajectory_groups,
)


def _check_ranks(error, group):
    """Stop all ranks together before the next distributed operation."""
    errors = [None] * torch.distributed.get_world_size(group)
    torch.distributed.all_gather_object(errors, error, group=group)
    if any(item is not None for item in errors):
        raise RuntimeError(f"Distributed rollout failed on ranks: {errors}")


def depo_step(
    policy,
    reference,
    optimizer,
    rows,
    processor,
    *,
    grade_answer,
    client,
    judge_state,
    canvas_start_id,
    canvas_end_id,
    device,
    group=None,
    audit=None,
    target_groups=64,
    round_groups=64,
    group_size=8,
    microbatch_size=2,
    max_rounds=20,
    max_prompt_length=8192,
    max_response_length=2048,
    canvas_steps=32,
    temperature=0.9,
    top_p=0.99,
    judge_model="gpt-5",
    fallback_model="gpt-6.1-sol",
    judge_workers=32,
    judge_group_concurrency=2,
    clip_grad_norm=None,
):
    """Generate and score prompt groups until one complete update is available.

    ``rows`` is a rank-local iterator over distinct, reproducibly ordered rows.
    The caller controls checkpointing and must resume from the last completed
    update, including its dataset cursor, RNG and judge state. ``audit``, if
    supplied, receives the row, decoded responses and judge records per group.
    All ranks must call this method with identical configuration and a Gloo group
    covering the same processes as the sharded policy.
    """
    dist = torch.distributed
    if not dist.is_available() or not dist.is_initialized():
        raise ValueError("A distributed process group is required")
    size = dist.get_world_size(group)
    if (
        round_groups < 1
        or round_groups % size
        or group_size < 2
        or max_rounds < 1
        or microbatch_size < 1
        or group_size % microbatch_size
        or judge_group_concurrency < 1
    ):
        raise ValueError("Invalid rollout or microbatch configuration")
    device = torch.device(device)
    tokenizer = processor.tokenizer
    collate = RolloutBatch(processor, group_size, max_prompt_length)
    accumulator = RolloutAccumulator(target_groups, group=group)
    fallback_rounds = []
    for _ in range(max_rounds):
        generated, pending = [], []
        with ThreadPoolExecutor(max_workers=judge_group_concurrency) as pool:
            for _ in range(round_groups // size):
                error = None
                try:
                    row = next(rows)
                    prompts = {
                        key: value.to(device)
                        if isinstance(value, torch.Tensor)
                        else value
                        for key, value in collate([row]).items()
                    }
                except Exception as exc:  # noqa: BLE001 - prevent peer ranks hanging
                    error = type(exc).__name__
                _check_ranks(error, group)
                responses, response_mask, states, recorded_mask = (
                    policy.generate_rollout(
                        prompts["input_ids"],
                        prompts["attention_mask"],
                        prompts["pixel_values"],
                        prompts["image_grid_thw"],
                        canvas_steps=canvas_steps,
                        max_new_tokens=max_response_length,
                        temperature=temperature,
                        top_p=top_p,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        sync_finished=True,
                        image_group_size=group_size,
                    )
                )
                error = None
                try:
                    empty_scores = torch.zeros(1, group_size)
                    record = collect_trajectory_groups(
                        prompts,
                        responses,
                        response_mask,
                        states,
                        recorded_mask,
                        empty_scores,
                        empty_scores,
                        torch.tensor([0]),
                        [0],
                    )[0]
                    future = pool.submit(
                        score_rollouts,
                        [row],
                        record["responses"],
                        record["response_mask"],
                        tokenizer,
                        grade_answer=grade_answer,
                        client=client,
                        state=judge_state,
                        model=judge_model,
                        fallback_model=fallback_model,
                        workers=judge_workers,
                    )
                    pending.append((row, record, future))
                except Exception as exc:  # noqa: BLE001 - propagate failure to every rank
                    error = type(exc).__name__
                _check_ranks(error, group)
            error = None
            for row, record, future in pending:
                try:
                    rewards, accuracy, decoded, records = future.result()
                    record["rewards"], record["accuracy"] = rewards[0], accuracy[0]
                    if audit is not None:
                        audit(row, decoded[0], records)
                    generated.append(record)
                except Exception as exc:  # noqa: BLE001 - propagate failure to every rank
                    error = type(exc).__name__
            _check_ranks(error, group)
        active_models = [None] * size
        dist.all_gather_object(
            active_models, judge_state.get("active_model", judge_model), group=group
        )
        if fallback_model and fallback_model in active_models:
            judge_state["active_model"] = fallback_model
        fallback_rounds.append(accumulator.add_groups(generated))
        if accumulator.accepted == target_groups:
            break
    else:
        raise RuntimeError("Could not collect enough rollout groups within max_rounds")
    batches, rewards, accuracy = accumulator.finish(microbatch_size)
    metrics = depo_update(
        policy,
        reference,
        optimizer,
        batches,
        rewards=rewards,
        accuracy=accuracy,
        canvas_start_id=canvas_start_id,
        canvas_end_id=canvas_end_id,
        temperature=temperature,
        clip_grad_norm=clip_grad_norm,
        device=device,
    )
    return metrics | {
        "consumed_groups": accumulator.consumed,
        "rounds": len(fallback_rounds),
        "filter_fallbacks": fallback_rounds,
        "judge_model": judge_state.get("active_model", judge_model),
    }


def train_updates(
    policy,
    reference,
    optimizer,
    dataset,
    processor,
    state,
    *,
    row_count,
    total_updates,
    checkpoint_dir,
    checkpoint_every=1,
    group=None,
    on_update=None,
    **step_options,
):
    """Train from a restored update boundary and publish periodic checkpoints.

    The caller must load a checkpoint into ``state`` and the model before
    resuming. No partial rollout is included in a checkpoint; a failed update is
    retried from its preceding checkpoint. API judge results should be audited
    by the caller because an external judge can change across retries.
    """
    if (
        not isinstance(total_updates, int)
        or total_updates < state.step
        or not isinstance(checkpoint_every, int)
        or checkpoint_every < 1
    ):
        raise ValueError("Invalid update count or checkpoint interval")
    dist = torch.distributed
    if not dist.is_available() or not dist.is_initialized():
        raise ValueError("A distributed process group is required")
    rows = iter(
        random_rank_rows(
            dataset,
            row_count=row_count,
            cursor=state.dataset_cursor,
            rank=dist.get_rank(group),
            world_size=dist.get_world_size(group),
            batch_groups=step_options.get("round_groups", 64),
        )
    )
    for _ in range(state.step, total_updates):
        metrics = depo_step(
            policy,
            reference,
            optimizer,
            rows,
            processor,
            judge_state=state.judge_state,
            group=group,
            **step_options,
        )
        state.step += 1
        state.dataset_cursor += metrics["consumed_groups"]
        if state.step % checkpoint_every == 0 or state.step == total_updates:
            save_checkpoint(
                Path(checkpoint_dir) / f"checkpoint-{state.step}",
                policy,
                optimizer,
                state,
            )
        error = None
        try:
            if on_update is not None:
                on_update(state.step, metrics)
        except Exception as exc:  # noqa: BLE001 - prevent peer ranks hanging
            error = type(exc).__name__
        _check_ranks(error, group)
