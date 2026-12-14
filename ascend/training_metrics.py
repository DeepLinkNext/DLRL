"""Capture response CE and sample raw logits from actual Ascend optimizer batches."""

from contextvars import ContextVar
import json
from pathlib import Path

import torch
import torch.distributed as dist

_active = ContextVar("dlrl_ascend_capture", default=None)


def write_metric(out, kind, step, data):
    path = Path(out) / f"training-{kind}" / f"step-{step}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"step": step, **data}, allow_nan=False) + "\n")
    tmp.replace(path)


class StepCapture:
    def __init__(self, device):
        # HCCL supports FP32 reductions. Two short-run batches fit exactly in its token count precision.
        self.totals = torch.zeros(4, dtype=torch.float32, device=device)
        self.sample = None
        self.writer = not dist.is_initialized() or dist.get_rank() == 0

    @torch.no_grad()
    def add(self, logits, labels, mask):
        keep = mask.bool()
        for scores, targets, selected in zip(
            logits.detach().split(64), labels.split(64), keep.split(64), strict=True,
        ):
            raw = scores.float()
            targets = targets.masked_fill(~selected, 0).long()
            nll = raw.logsumexp(dim=-1) - raw.gather(-1, targets[:, None]).squeeze(-1)
            self.totals[0].add_(nll.masked_fill(~selected, 0).sum())
            self.totals[1].add_(selected.sum())
            if self.writer and self.sample is None:
                positions = selected.nonzero().flatten()
                if positions.numel():
                    index = int(positions[0])
                    self.sample = {
                        "logits": raw[index].cpu(),
                        "target_token_id": int(targets[index]),
                        "source_dtype": str(scores.dtype),
                    }

    @torch.no_grad()
    def add_loss(self, loss):
        self.totals[2].add_(loss.detach().float())
        self.totals[3].add_(1)

    def finish(self, directory, step, scope, group=None, loss_metadata=None):
        if dist.is_initialized():
            dist.all_reduce(self.totals, group=group)
        if not self.writer:
            return
        nll, tokens, loss, loss_count = self.totals.tolist()
        if not tokens or self.sample is None or not torch.isfinite(self.sample["logits"]).all():
            raise RuntimeError(f"Missing finite raw logits or response CE for step {step}")
        write_metric(directory, "ce", step, {
            "ce_nats_per_token": nll / tokens, "nll_sum": nll, "tokens": int(tokens),
            "target_scope": scope, "temperature": 1.0,
        })
        if loss_count:
            write_metric(directory, "loss", step, {
                "loss": loss / loss_count, "metric": "trl/dpo_loss", **(loss_metadata or {}),
            })
        path = Path(directory) / "training-logits" / f"step-{step}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save({"global_step": step, **self.sample}, tmp)
        tmp.replace(path)


def update_verl(actor, data, step, directory):
    from verl.utils.device import get_device_id, get_device_name

    capture = StepCapture(torch.device(get_device_name(), get_device_id()))
    token = _active.set(capture)
    try:
        result = actor.train_mini_batch(data=data)
    finally:
        _active.reset(token)
    capture.finish(directory, step, "response", group=actor.engine.get_data_parallel_group())
    return result


@torch.no_grad()
def record_verl_logits(logits, batch):
    capture = _active.get()
    if capture is None:
        return
    if hasattr(logits, "full_tensor"):
        logits = logits.full_tensor()
    masks = batch["response_mask"]
    responses = batch["responses"]
    inputs = batch["input_ids"]
    if not inputs.is_nested:
        raise ValueError("Ascend CE expects verl V1 unpadded input IDs")
    for i, (ids, mask) in enumerate(zip(inputs.unbind(), masks.unbind(), strict=True)):
        if responses.is_nested:
            response_length = responses[i].numel()
        else:
            prompt_width = batch["prompts"].shape[1]
            response_length = int(batch["attention_mask"][i, prompt_width:].sum())
        if response_length:
            start = ids.numel() - response_length
            if start <= 0 or ids.numel() > logits.shape[1] or mask.numel() < response_length:
                raise ValueError("verl input IDs, response mask and raw logits are misaligned")
            capture.add(logits[i, start - 1:ids.numel() - 1], ids[start:], mask[:response_length])


def record_verl_loss(directory, step, metrics):
    if "actor/loss" not in metrics or "actor/grad_norm" not in metrics:
        raise ValueError(f"verl step {step} has no optimizer loss or gradient norm")
    mfu = float(metrics.get("perf/mfu/actor") or 0)
    write_metric(directory, "loss", step, {
        "loss": float(metrics["actor/loss"]), "metric": "actor/loss",
        "policy_gradient_loss": float(metrics["actor/pg_loss"]),
        "gradient_norm": float(metrics["actor/grad_norm"]),
        "learning_rate": float(metrics["actor/lr"]),
        "actor_mfu": mfu if mfu > 0 else None,
        "mfu_source": "verl perf/mfu/actor",
        **({"mfu_unavailable_reason": "verl actor MFU absent or zero"}
           if not mfu > 0 else {}),
        **{name: float(metrics[key]) for name, key in {
            "step_seconds": "timing_s/step",
            "rollout_seconds": "timing_s/gen", "actor_seconds": "timing_s/update_actor",
            "throughput_toks_per_s_per_device": "perf/throughput",
            "peak_allocated_gib": "actor/perf/max_memory_allocated_gb",
        }.items() if key in metrics},
    })
