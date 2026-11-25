"""Compare raw policy logits or token log-probs on a fixed continuation."""

import argparse
import hashlib
import json
import math
from pathlib import Path

from profiles import MODELS


def policy_scores(path, profile, ids, start, device, full_logits=False):
    import inspect
    import torch
    from hf import load_policy

    if device == "npu":
        import torch_npu
    if device == "dcu":
        if torch.version.hip is None:
            raise ValueError("DCU capture requires a HIP build of PyTorch")
        device = "cuda"
    elif device == "cuda" and torch.version.hip is not None:
        raise ValueError("Select --device dcu for HIP")
    model = load_policy(path, profile, dtype=torch.bfloat16).to(device).eval()
    kwargs = {}
    keep = len(ids) - start + 1
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        kwargs["logits_to_keep"] = keep
    tokens = torch.tensor([ids], device=device, dtype=torch.long)
    with torch.inference_mode():
        logits = model(input_ids=tokens, use_cache=False, **kwargs).logits[0, -keep:-1]
        if full_logits:
            return logits.to(device="cpu", dtype=torch.float32).numpy()
        # Bound the FP32 temporary by working on blocks along the sequence.
        parts = []
        for scores, targets in zip(logits.split(32), tokens[0, start:].split(32), strict=True):
            scores = scores.float()
            parts.append(scores.gather(-1, targets[:, None]).squeeze(-1) - scores.logsumexp(dim=-1))
        return torch.cat(parts).tolist()


def rollout_logprobs(path, profile, ids, start, tp, memory, device):
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.platforms import current_platform

    expected = "cuda" if device == "dcu" else device
    if current_platform.device_type != expected or (device == "dcu" and not current_platform.is_rocm()):
        raise ValueError(f"Requested {device}; vLLM selected {current_platform.device_type}")

    kwargs = {"limit_mm_per_prompt": {"image": 0, "video": 0}} if profile.family in {"qwen", "intern", "gemma"} and profile.hub_id != "Qwen/Qwen3-4B" else {}
    engine = LLM(
        model=str(path), dtype="bfloat16", tensor_parallel_size=tp, enforce_eager=True,
        max_model_len=len(ids) + 1, gpu_memory_utilization=memory,
        max_num_seqs=1, max_num_batched_tokens=max(2048, len(ids) + 1),
        trust_remote_code=profile.trust_code, generation_config="vllm",
        logprobs_mode="raw_logprobs", **kwargs,
    )
    params = SamplingParams(prompt_logprobs=1, temperature=0, max_tokens=1)
    request = engine.generate([TokensPrompt(prompt_token_ids=ids)], params, use_tqdm=False)[0]
    if request.prompt_token_ids != ids or len(request.prompt_logprobs) != len(ids):
        raise ValueError("Rollout changed the supplied token sequence")
    return [request.prompt_logprobs[i][ids[i]].logprob for i in range(start, len(ids))]


def capture(args):
    from hf import prompt_ids
    from transformers import AutoTokenizer

    profile = MODELS[args.model]
    probe = json.loads(args.probe.read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        args.checkpoint, trust_remote_code=profile.trust_code, local_files_only=True,
    )
    prompt = prompt_ids(tokenizer, probe["messages"], profile)
    response = tokenizer(probe["response"], add_special_tokens=False)["input_ids"]
    if not response or len(prompt) + len(response) > 2048 or len(response) > 256:
        raise ValueError("Use 1–256 continuation tokens and at most 2048 tokens total")
    ids = prompt + response
    config = (args.checkpoint / "config.json").read_bytes()
    result = {"model": args.model, "backend": args.backend, "device": args.device,
              "config_sha256": hashlib.sha256(config).hexdigest(),
              "token_ids": ids, "response_start": len(prompt)}
    if args.full_logits:
        import numpy as np

        if args.backend != "policy":
            raise ValueError("Full logits are available for policy capture")
        weights = {}
        for path in sorted(args.checkpoint.glob("*.safetensors")):
            with path.open("rb") as stream:
                weights[path.name] = hashlib.file_digest(stream, "sha256").hexdigest()
        if not weights:
            raise ValueError("Full-logits capture needs a safetensors checkpoint")
        result["weight_sha256"] = weights
        logits = policy_scores(args.checkpoint, profile, ids, len(prompt), args.device, full_logits=True)
        if logits.shape[0] != len(response) or not np.isfinite(logits).all():
            raise ValueError("Unexpected or non-finite full logits")
        with args.output.open("wb") as stream:
            np.savez_compressed(stream, metadata=json.dumps(result), logits=logits)
        return
    if args.backend == "policy":
        values = policy_scores(args.checkpoint, profile, ids, len(prompt), args.device)
    else:
        values = rollout_logprobs(args.checkpoint, profile, ids, len(prompt), args.tp or profile.tp,
                                  args.memory, args.device)
    if len(values) != len(response) or not all(map(math.isfinite, values)):
        raise ValueError("Unexpected or non-finite response log-probs")
    result["logprobs"] = values
    args.output.write_text(json.dumps(result) + "\n")


def compare(args):
    left = json.loads(args.left.read_text())
    right = json.loads(args.right.read_text())
    for field in ("model", "config_sha256", "token_ids", "response_start"):
        if left[field] != right[field]:
            raise ValueError(f"Cannot compare while {field} differs")
    a, b = left["logprobs"], right["logprobs"]
    expected = len(left["token_ids"]) - left["response_start"]
    if not a or len(a) != expected or len(b) != expected or not all(map(math.isfinite, a + b)):
        raise ValueError("Missing, misaligned or non-finite log-probs")
    errors = sorted(abs(x - y) for x, y in zip(a, b, strict=True))
    mae = sum(errors) / len(errors)
    p95 = errors[math.ceil(0.95 * len(errors)) - 1]
    print(json.dumps({"tokens": len(errors), "mean_abs": mae, "p95_abs": p95, "max_abs": errors[-1]}))
    if mae > args.mean_limit or errors[-1] > args.max_limit:
        raise SystemExit("Train/rollout log-prob tolerance exceeded")


def compare_logits(args):
    import numpy as np

    if not 0 < args.limit <= 1:
        raise ValueError("Use a fractional relative L2 limit in (0, 1]")
    with np.load(args.reference, allow_pickle=False) as left, np.load(args.candidate, allow_pickle=False) as right:
        ref, cand = (json.loads(file["metadata"].item()) for file in (left, right))
        for field in ("model", "backend", "config_sha256", "weight_sha256", "token_ids", "response_start"):
            if ref[field] != cand[field]:
                raise ValueError(f"Cannot compare while {field} differs")
        a, b = (file["logits"].astype(np.float64) for file in (left, right))
    rows = len(ref["token_ids"]) - ref["response_start"]
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != rows or not a.size:
        raise ValueError("Empty or misaligned full logits")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite full logits")
    diff = b - a
    reference_norm = np.linalg.norm(a, axis=1)
    if np.any(reference_norm == 0):
        raise ValueError("Cannot measure relative error for a zero reference row")
    row_error = np.linalg.norm(diff, axis=1) / reference_norm
    report = {"tokens": rows, "vocab_size": a.shape[1], "limit": args.limit,
              "relative_l2": float(np.linalg.norm(diff) / np.linalg.norm(a)),
              "max_token_relative_l2": float(row_error.max()),
              "max_abs": float(np.abs(diff).max()), "rmse": float(np.sqrt((diff ** 2).mean())),
              "top1_agreement": float((a.argmax(axis=1) == b.argmax(axis=1)).mean())}
    print(json.dumps(report))
    if report["max_token_relative_l2"] > args.limit:
        raise SystemExit("Full-logits tolerance exceeded")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("capture")
    run.add_argument("--model", choices=MODELS, required=True)
    run.add_argument("--backend", choices=["policy", "rollout"], required=True)
    run.add_argument("--device", choices=["npu", "cuda", "dcu"], default="npu")
    run.add_argument("--full-logits", action="store_true", help="write raw full-vocabulary policy logits as NPZ")
    run.add_argument("--tp", type=int)
    run.add_argument("--memory", type=float, default=0.45)
    for name in ("checkpoint", "probe", "output"):
        run.add_argument(f"--{name}", required=True, type=Path)
    check = sub.add_parser("compare")
    for name in ("left", "right"):
        check.add_argument(f"--{name}", required=True, type=Path)
    check.add_argument("--mean-limit", type=float, required=True)
    check.add_argument("--max-limit", type=float, required=True)
    logits = sub.add_parser("compare-logits")
    logits.add_argument("--reference", type=Path, required=True)
    logits.add_argument("--candidate", type=Path, required=True)
    logits.add_argument("--limit", type=float, default=0.05)
    args = parser.parse_args()
    {"capture": capture, "compare": compare, "compare-logits": compare_logits}[args.action](args)


if __name__ == "__main__":
    main()
