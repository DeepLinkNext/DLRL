"""Save one raw training logit slice per tensor-parallel rank and update."""

import os
from pathlib import Path

import torch


def record_slime_logits(logits, tokens, rollout_id, step_id):
    root = os.environ.get("DLRL_TRAIN_LOGITS_DIR")
    if not root:
        return

    from megatron.core import parallel_state

    if not parallel_state.is_pipeline_last_stage() or parallel_state.get_data_parallel_rank() != 0:
        return
    rank = parallel_state.get_tensor_model_parallel_rank()
    path = Path(root) / f"step-{rollout_id + 1}-tp{rank}.pt"
    if path.exists():
        return
    if step_id != 0 or logits.ndim != 3:
        raise ValueError(f"Unexpected Slime train output at rollout {rollout_id}, step {step_id}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "logits": logits.detach()[0, 0].float().cpu(),
            "source_dtype": str(logits.dtype),
            "token_id": int(tokens[0, 0]),
            "token_position": 0,
            "tensor_parallel_rank": rank,
        },
        tmp,
    )
    tmp.replace(path)


async def dapo_reward(args, sample, **kwargs):
    """Integer correctness with a linear penalty over the last 384 tokens."""
    from slime.rollout.rm_hub.math_dapo_utils import compute_score

    score = compute_score(sample.response, sample.label)["score"]
    buffer = 384
    excess = max(0, sample.response_length - (args.rollout_max_response_len - buffer))
    return score - min(1.0, excess / buffer)
