"""Record token-weighted response cross entropy for an optimizer update."""

from contextvars import ContextVar
import json
import os
from pathlib import Path

import torch
import torch.distributed as dist


_step_totals = ContextVar("dlrl_step_ce", default=None)


def begin_step():
    if os.environ.get("DLRL_RECORD_TRAIN_CE") == "1" and os.environ.get("DLRL_TRAIN_LOGITS_DIR"):
        return _step_totals.set([])
    return None


def recording_ce():
    return _step_totals.get() is not None


@torch.no_grad()
def add_nll(nll, mask):
    totals = _step_totals.get()
    if totals is None:
        return
    mask = mask.to(device=nll.device, dtype=torch.bool)
    totals.append(torch.stack((nll.masked_fill(~mask, 0).sum(dtype=torch.float64),
                               mask.sum().to(torch.float64))))


@torch.no_grad()
def add_token_ce(logits, target, mask):
    if not recording_ce():
        return
    if hasattr(logits, "to_local"):
        logits = logits.to_local()
    for row, labels, keep in zip(logits.detach(), target, mask, strict=True):
        labels = labels.to(device=row.device).masked_fill(~keep.to(device=row.device, dtype=torch.bool), 0)
        for block, block_labels, block_mask in zip(row.split(128), labels.split(128), keep.split(128), strict=True):
            scores = block.float()
            nll = scores.logsumexp(dim=-1) - scores.gather(-1, block_labels[:, None]).squeeze(-1)
            add_nll(nll, block_mask)


def finish_step(token, step, group=None, *, writer=True, aggregate=True, scope="response"):
    if token is None:
        return
    totals = _step_totals.get()
    _step_totals.reset(token)
    if not aggregate:
        return
    total = torch.stack(totals).sum(dim=0) if totals else torch.zeros(2, dtype=torch.float64, device="cuda")
    if dist.is_initialized():
        dist.all_reduce(total, group=group)
    if not writer:
        return
    nll, tokens = total.tolist()
    if not tokens:
        raise RuntimeError(f"No {scope} token CE measurements for step {step}")
    directory = Path(os.environ["DLRL_TRAIN_LOGITS_DIR"]).parent / "training-ce"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f"step-{step}.json"
    temporary = target.with_suffix(".tmp")
    value = {"step": step, "ce_nats_per_token": nll / tokens, "nll_sum": nll,
             "tokens": int(tokens), "target_scope": scope, "temperature": 1.0}
    temporary.write_text(json.dumps(value, allow_nan=False) + "\n")
    temporary.replace(target)
    print(f"DLRL token CE at step {step}: {value}", flush=True)
