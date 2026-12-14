"""DLRL policy objectives. Only PyTorch tensors cross this interface."""

from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

OnlineAlgorithm = Literal["grpo", "reinforce++", "dapo"]


@torch.no_grad()
def outcome_advantages(rewards: Tensor, response_mask: Tensor, algorithm: OnlineAlgorithm) -> Tensor:
    """Use [prompt, response] rewards and [prompt, response, token] masks.

    Compute this once on the global rollout batch before sharding or packing.
    Every group has at least two responses. DAPO receives already selected groups
    and length-shaped rewards. REINFORCE++ uses the Baseline variant.
    """
    if (rewards.ndim != 2 or rewards.shape[1] < 2
            or response_mask.ndim != 3 or response_mask.shape[:2] != rewards.shape):
        raise ValueError("Expected grouped rewards and response-token masks")
    rewards = rewards.float()
    mask = response_mask.bool()
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    if algorithm in ("grpo", "dapo"):
        return (centered / (rewards.std(dim=1, keepdim=True) + 1e-6)).unsqueeze(-1) * mask
    if algorithm == "reinforce++":
        values = centered.unsqueeze(-1).expand_as(mask).masked_fill(~mask, 0)
        count = mask.sum().clamp_min(1)
        mean = values.sum() / count
        delta = (values - mean).masked_fill(~mask, 0)
        variance = delta.square().sum() / (count - 1).clamp_min(1)
        return delta * torch.rsqrt(variance + 1e-8)
    raise ValueError(f"Unknown online algorithm: {algorithm}")


@torch.no_grad()
def dapo_groups(accuracy: Tensor) -> Tensor:
    """Keep groups with different verifier outcomes before applying length rewards."""
    if accuracy.ndim != 2 or accuracy.shape[1] < 2:
        raise ValueError("Expected a matrix of verifier outcomes by prompt")
    return accuracy.amin(dim=1) != accuracy.amax(dim=1)


def policy_terms(
    log_probs: Tensor, old_log_probs: Tensor, advantages: Tensor, response_mask: Tensor,
    *, clip_low: float = 0.2, clip_high: float = 0.2, dual_clip: float = 3.0,
) -> Tensor:
    """Clipped online policy terms in FP32, indexed by response token."""
    if not (log_probs.shape == old_log_probs.shape == advantages.shape == response_mask.shape):
        raise ValueError("Online tensors must refer to the same response tokens")
    keep = response_mask.bool()
    delta = (log_probs.float() - old_log_probs.detach().float()).masked_fill(~keep, 0)
    ratio = delta.clamp(-20, 20).exp()
    advantage = advantages.detach().float().masked_fill(~keep, 0)
    loss = torch.maximum(-advantage * ratio, -advantage * ratio.clamp(1 - clip_low, 1 + clip_high))
    return torch.where(advantage < 0, torch.minimum(loss, -advantage * dual_clip), loss)


def online_loss_sums(terms: Tensor, response_mask: Tensor, *, token_mean: bool) -> tuple[Tensor, Tensor]:
    """Return a differentiable numerator and an integer normalization count.

    Sum counts over the complete batch, then scale each rank's numerator by
    data-parallel world size / global count before averaged gradient reduction.
    """
    if terms.shape != response_mask.shape or terms.ndim < 2:
        raise ValueError("Expected token losses and masks with the same shape")
    keep = response_mask.bool()
    token_counts = keep.sum(dim=-1)
    sequence_sums = terms.masked_fill(~keep, 0).sum(dim=-1)
    if token_mean:
        return sequence_sums.sum(), token_counts.sum()
    return (sequence_sums / token_counts.clamp_min(1)).sum(), token_counts.ne(0).sum()


def dpo_terms(
    policy_chosen: Tensor, policy_rejected: Tensor, ref_chosen: Tensor, ref_rejected: Tensor, *, beta: float = 0.05,
) -> Tensor:
    """DPO sigmoid loss for full response log-probability sums, one value per pair."""
    if not (policy_chosen.shape == policy_rejected.shape == ref_chosen.shape == ref_rejected.shape):
        raise ValueError("DPO tensors must refer to the same preference pairs")
    diff = policy_chosen.float() - policy_rejected.float()
    ref_diff = ref_chosen.detach().float() - ref_rejected.detach().float()
    return -F.logsigmoid(beta * (diff - ref_diff))
