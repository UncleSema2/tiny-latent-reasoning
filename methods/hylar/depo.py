"""Decoupled policy objective and rewards for HyLaR."""

import math
import re

import torch


def response_text(response):
    """Collapse canvas spans and remove generation terminators for judging."""
    response = re.sub(
        r"(<\|canvas_start\|>).*?(<\|canvas_end\|>)",
        r"\1<canvas>\2",
        response,
        flags=re.DOTALL,
    )
    return response.replace("<|endoftext|>", "").replace("<|im_end|>", "")


def _reward_text(response):
    return re.sub(r"\s*(<|>|/)\s*", r"\1", response_text(response))


def format_reward(response):
    """Score the released think/canvas/answer format after collapsing canvas spans."""
    response = _reward_text(response)
    pattern = (
        r"\s*<think>.*?</think>"
        r"(?:\s*<\|canvas_start\|><canvas><\|canvas_end\|>\s*<think>.*?</think>)+"
        r"\s*<answer>.*?</answer>\s*"
    )
    return float(re.fullmatch(pattern, response, flags=re.DOTALL) is not None)


def repetition_score(response):
    """Measure repeated n-grams, consecutive blocks and lines as in the released reward."""
    text = _reward_text(response)
    words = re.sub(r"<\|.*?\|>|</?(?:think|answer)>", " ", text).split()
    if len(words) < 5:
        return 0.0
    ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
    score = 1 - len(set(ngrams)) / len(ngrams)
    if len(words) >= 100:
        for width in (50, 25):
            for start in range(len(words) - 2 * width + 1):
                block = words[start : start + width]
                end = start + width
                while words[end : end + width] == block:
                    end += width
                score = max(
                    score, (end - start) / len(words) if end > start + width else 0
                )
    lines = [line.strip() for line in text.split("\n") if len(line.strip()) > 10]
    if len(lines) > 2:
        score = max(score, 1 - len(set(lines)) / len(lines))
    return score


def outcome_reward(response, correctness, response_length, reference_length):
    """Combine the released accuracy, format and response-length rewards."""
    accuracy = float(correctness == 1)
    if repetition_score(response) > 0.5:
        accuracy = -1.0
    formatting = format_reward(response)
    excess = max(response_length - reference_length, 0) if reference_length else 0
    return {
        "overall": 0.9 * accuracy + 0.1 * formatting - 0.001 * excess,
        "accuracy": accuracy,
        "format": formatting,
    }


def latent_positions(response_ids, start_id, end_id):
    """Mark positions inside completed canvas spans, excluding their delimiters."""
    result = torch.zeros_like(response_ids, dtype=torch.bool)
    for index, row in enumerate(response_ids):
        starts = (row == start_id).nonzero().flatten().tolist()
        ends = (row == end_id).nonzero().flatten().tolist()
        end_index = 0
        for start in starts:
            while end_index < len(ends) and ends[end_index] <= start:
                end_index += 1
            if end_index == len(ends):
                break
            result[index, start + 1 : ends[end_index]] = True
            end_index += 1
    return result


def group_advantages(rewards, eps=1e-6):
    """Normalize outcome rewards across the rollout dimension."""
    if rewards.ndim != 2 or rewards.shape[1] < 2:
        raise ValueError(
            "Rewards must have shape (groups, rollouts), with at least two rollouts"
        )
    return (rewards - rewards.mean(dim=1, keepdim=True)) / (
        rewards.std(dim=1, keepdim=True, correction=1) + eps
    )


def valid_groups(accuracy, low=0.1, high=0.9):
    """Keep rollout groups whose mean accuracy lies strictly between the bounds."""
    if accuracy.ndim != 2 or not 0 <= low <= high <= 1:
        raise ValueError("Invalid rollout accuracies or filter bounds")
    mean = accuracy.float().mean(dim=1)
    return (mean > low) & (mean < high)


def select_groups(accuracy, remaining):
    """Select groups for an update, including the released all-filtered fallback."""
    if remaining < 1:
        raise ValueError("Remaining group count must be positive")
    keep = valid_groups(accuracy)
    if not keep.numel():
        raise ValueError("At least one rollout group is required")
    fallback = not bool(keep.any())
    if fallback:
        keep = torch.ones_like(keep)
    return keep.nonzero().flatten()[:remaining], fallback


def filter_format_groups(responses, indices):
    """Apply the released whole-group format filter after accuracy filtering.

    ``responses`` contains one list of decoded responses per group. If this
    stage would remove every selected group, the released trainer keeps them.
    """
    if indices.ndim != 1 or indices.dtype != torch.long or not indices.numel():
        raise ValueError("At least one group index is required")
    if any(index < 0 or index >= len(responses) for index in indices.tolist()):
        raise ValueError("Group index is out of range")
    pattern = (
        r"\s*<think>.*?</think>"
        r"(?:\s*<\|canvas_start\|><canvas><\|canvas_end\|>\s*<think>.*?</think>)+"
        r"\s*<answer>.*?</answer>\s*"
    )
    keep = [
        index
        for index in indices.tolist()
        if responses[index]
        and all(
            re.fullmatch(pattern, response_text(response), flags=re.DOTALL) is not None
            for response in responses[index]
        )
    ]
    fallback = not keep
    return (indices if fallback else indices.new_tensor(keep)), fallback


def select_round_groups(accuracy, responses, remaining, *, format_filter=False):
    """Filter a rollout round before taking the remaining groups for an update.

    The released main training script disables its optional format filter.
    """
    if accuracy.ndim != 2 or len(responses) != accuracy.shape[0]:
        raise ValueError("Responses must have the same group shape as accuracies")
    if any(len(group) != accuracy.shape[1] for group in responses):
        raise ValueError("Responses must have the same group shape as accuracies")
    selected, accuracy_fallback = select_groups(accuracy, accuracy.shape[0])
    format_fallback = False
    if format_filter:
        selected, format_fallback = filter_format_groups(responses, selected)
    if remaining < 1:
        raise ValueError("Remaining group count must be positive")
    return selected[:remaining], {
        "accuracy_fallback": accuracy_fallback,
        "format_fallback": format_fallback,
    }


def masked_mean(values, mask):
    mask = mask.to(values.dtype)
    return (values * mask).sum() / mask.sum().clamp_min(1)


def clipped_policy_loss(old_logp, logp, advantages, mask, low, high, dual=3.0):
    """Dual-clipped PPO loss on the selected response positions."""
    if not (0 <= low < 1 and high >= 0 and dual > 1):
        raise ValueError("Invalid clipping parameters")
    delta = (logp.float() - old_logp.float()).clamp(-10, 10)
    ratio = delta.exp()
    clipped = delta.clamp(math.log1p(-low), math.log1p(high)).exp()
    raw_loss = -advantages * ratio
    standard = torch.maximum(raw_loss, -advantages * clipped)
    loss = torch.where(
        advantages < 0, torch.minimum(standard, -dual * advantages), standard
    )
    return masked_mean(loss, mask)


def latent_log_score(hidden, latent, kappa=0.01):
    """Released score, omitting the constant which cancels in its ratio.

    This is an unnormalized dot product, as in the released code.
    """
    return kappa * (hidden.float() * latent.to(hidden).float()).sum(dim=-1)


def replay_log_probs(token_log_probs, hidden, rollout_latents, latent_mask, kappa=0.01):
    """Apply the released padding-free replay's latent scores to response log-probs.

    The released actor replaces scores at full-sequence hidden-state positions,
    then slices one position before each response token. Consequently, a canvas
    score at position i is assigned to the response token at position i + 1.
    """
    if (
        token_log_probs.ndim != 2
        or hidden.ndim != 3
        or rollout_latents.shape != hidden.shape
        or latent_mask.shape != hidden.shape[:2]
        or token_log_probs.shape[0] != hidden.shape[0]
        or token_log_probs.shape[1] == 0
        or token_log_probs.shape[1] >= hidden.shape[1]
    ):
        raise ValueError("Incompatible response and replay tensor shapes")
    length = token_log_probs.shape[1]
    positions = slice(-length - 1, -1)
    scores = latent_log_score(
        hidden[:, positions], rollout_latents[:, positions].detach(), kappa
    ).to(hidden.dtype)
    return torch.where(latent_mask[:, positions].bool(), scores, token_log_probs)


def latent_drift(hidden, rollout_latent, mask, kappa=0.01):
    """Released latent regularizer; its unnormalized form can be negative."""
    return masked_mean(
        kappa * (1 - (hidden.float() * rollout_latent.to(hidden).float()).sum(-1)), mask
    )


def depo_loss(
    old_logp,
    logp,
    ref_logp,
    advantages,
    response_mask,
    latent_mask,
    hidden,
    rollout_latent,
    token_kl_coef=0.01,
    latent_kl_coef=0.005,
    latent_weight=0.5,
    kappa=0.01,
    latent_kl_mask=None,
):
    latent = response_mask.bool() & latent_mask.bool()
    token = response_mask.bool() & ~latent_mask.bool()
    token_loss = clipped_policy_loss(old_logp, logp, advantages, token, 0.2, 0.28)
    latent_loss = clipped_policy_loss(old_logp, logp, advantages, latent, 0.05, 0.05)
    difference = (ref_logp.float() - logp.float()).clamp(-10, 10)
    token_kl = masked_mean((difference.exp() - difference - 1).clamp(-10, 10), token)
    kl_mask = latent if latent_kl_mask is None else latent & latent_kl_mask.bool()
    latent_kl = latent_drift(hidden, rollout_latent.detach(), kl_mask, kappa)
    return (
        token_loss
        + latent_weight * latent_loss
        + token_kl_coef * token_kl
        + latent_kl_coef * latent_kl
    )
