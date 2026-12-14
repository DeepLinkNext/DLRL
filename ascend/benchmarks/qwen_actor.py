"""Measure Qwen3.5 policy forward/backward on a fixed rollout response prefix."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import torch_npu
from torch.nn import functional as F
from transformers import AutoTokenizer

from ascend.hf import load_policy
from ascend.profiles import MODELS
from native.qwen35 import set_gdn_backend


def choose_tokens(tokenizer, rollout, length):
    with rollout.open() as stream:
        for line in stream:
            row = json.loads(line)
            prompt = tokenizer.encode(row["input"], add_special_tokens=False)
            response = tokenizer.encode(row["output"], add_special_tokens=False)
            if len(prompt) + len(response) >= length and len(prompt) <= length - 65:
                return (prompt + response)[:length]
    raise ValueError(f"Rollout contains no usable sequence of {length} tokens")


def run(model, tokens, watched, repetitions):
    last = torch.arange(tokens.shape[1] - 65, tokens.shape[1] - 1, device=tokens.device)
    targets = tokens[:, last + 1].reshape(-1)
    samples = []
    for iteration in range(repetitions + 1):
        model.zero_grad(set_to_none=True)
        torch.npu.synchronize()
        if iteration:
            torch.npu.reset_peak_memory_stats()
        start = perf_counter()
        logits = model(input_ids=tokens, use_cache=False, logits_to_keep=last).logits
        nll = F.cross_entropy(logits.float().reshape(64, -1), targets, reduction="none")
        torch.npu.synchronize()
        forward = perf_counter() - start
        nll.mean().backward()
        torch.npu.synchronize()
        if iteration:
            samples.append((forward, perf_counter() - start, torch.npu.max_memory_allocated()))
    return {"forward_s": median(row[0] for row in samples), "total_s": median(row[1] for row in samples),
            "peak_gib": max(row[2] for row in samples) / 2 ** 30,
            "ce": float(nll.detach().mean().cpu())}, (nll.detach().float().cpu(), watched.grad.detach().float().cpu())


def relative_errors(reference, candidate):
    result = {}
    for name, expected, actual in zip(("response_log_probs", "layer_gradient"), reference, candidate, strict=True):
        expected, actual = expected.double(), actual.double()
        if not (torch.isfinite(expected).all() and torch.isfinite(actual).all()):
            raise RuntimeError(f"Nonfinite {name}")
        result[name] = float((expected - actual).norm() / expected.norm().clamp_min(1e-12))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 2048])
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--backend", choices=("pytorch", "triton_ascend", "triton_fp32", "blocked_inverse"),
                        default="triton_ascend")
    args = parser.parse_args()
    if min(args.lengths) < 66 or args.repetitions < 1:
        parser.error("Expected lengths of at least 66 and positive repetitions")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    sequences = {length: choose_tokens(tokenizer, args.rollout, length) for length in args.lengths}
    torch.manual_seed(427)
    model = load_policy(args.checkpoint, MODELS["qwen35-4b"], dtype=torch.bfloat16, low_cpu_mem_usage=True).npu()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    watched = next(p for name, p in model.named_parameters() if name.endswith("linear_attn.in_proj_qkv.weight"))
    print(json.dumps({"device": torch.npu.get_device_name(), "gdn_layers": set_gdn_backend(model, "pytorch")}),
          flush=True)
    for length, sequence in sequences.items():
        print(json.dumps({"length": length, "token_ids_sha256": hashlib.sha256(
            json.dumps(sequence).encode()).hexdigest()}), flush=True)
        tokens = torch.tensor([sequence], device="npu")
        set_gdn_backend(model, "pytorch")
        baseline, reference = run(model, tokens, watched, args.repetitions)
        set_gdn_backend(model, args.backend)
        candidate, actual = run(model, tokens, watched, args.repetitions)
        print(json.dumps({"length": length, "baseline": baseline, "backend": args.backend, "candidate": candidate,
                          "relative_l2": relative_errors(reference, actual),
                          "gradient_cosine": float(F.cosine_similarity(
                              reference[1].flatten().double(), actual[1].flatten().double(), dim=0, eps=1e-30,
                          )),
                          "speedup": baseline["total_s"] / candidate["total_s"]}), flush=True)


if __name__ == "__main__":
    main()
