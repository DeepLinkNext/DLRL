"""Capture and compare answer-token CE and full policy logits on frozen GSM8K examples."""

import argparse
import hashlib
import inspect
import json
from pathlib import Path

from profiles import MODELS

SUFFIX = "\n\nPut your final answer in a LaTeX boxed expression."


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def capture(args):
    import numpy as np
    import pyarrow.parquet as pq
    import torch
    from transformers import AutoTokenizer

    from hf import load_policy, prompt_ids

    if args.device == "npu":
        import torch_npu  # Registers the NPU device.

    manifest = json.loads(args.manifest.read_text())
    test_hash = sha256(args.test)
    if test_hash != manifest["sha256"]["test.parquet"]:
        raise ValueError("Test parquet differs from the frozen manifest")
    rows = pq.read_table(args.test, columns=["problem", "answer"]).to_pylist()
    indices = manifest["test_source_indices"]
    if len(rows) != 16 or len(indices) != 16 or len({row["problem"] for row in rows}) != 16:
        raise ValueError("Expected 16 unique frozen GSM8K examples")

    profile = MODELS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=profile.trust_code, local_files_only=True,
    )
    model = load_policy(args.checkpoint, profile, dtype=torch.bfloat16).to(args.device).eval()
    supports_logits_to_keep = "logits_to_keep" in inspect.signature(model.forward).parameters
    metadata = {"model": args.model, "step": args.step, "test_sha256": test_hash,
                "source_indices": indices, "examples": []}
    score_rows = []
    targets = []
    for row in rows:
        messages = [{"role": "user", "content": row["problem"] + SUFFIX}]
        prompt = prompt_ids(tokenizer, messages, profile)
        response = tokenizer(r"\boxed{" + str(row["answer"]) + "}", add_special_tokens=False)["input_ids"]
        if not response:
            raise ValueError("Empty tokenized target")
        count = len(response)
        ids = torch.tensor([prompt + response], device=args.device, dtype=torch.long)
        kwargs = {"logits_to_keep": count + 1} if supports_logits_to_keep else {}
        with torch.inference_mode():
            scores = model(input_ids=ids, use_cache=False, **kwargs).logits[0, -count - 1:-1]
            score_rows.append(scores.float().cpu().numpy())
        targets.extend(response)
        metadata["examples"].append({"prompt": prompt, "target": response})
    logits = np.concatenate(score_rows)
    if not np.isfinite(logits).all():
        raise ValueError("Non-finite logits")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, metadata=json.dumps(metadata), logits=logits, targets=targets)
    temporary.replace(args.output)
    print(f"Captured step {args.step}: {len(rows)} questions, {len(targets)} answer tokens", flush=True)


def compare(args):
    import numpy as np

    if not 0 < args.limit <= 1:
        raise ValueError("Expected a relative error threshold in (0, 1]")
    reports = []
    for step in args.steps:
        name = f"step-{step}.npz"
        with np.load(args.reference / name, allow_pickle=False) as left, np.load(
            args.candidate / name, allow_pickle=False
        ) as right:
            reference = json.loads(left["metadata"].item())
            if reference != json.loads(right["metadata"].item()) or reference["step"] != step:
                raise ValueError(f"Step {step}: model, questions, tokens or training step differ")
            targets = left["targets"]
            if not np.array_equal(targets, right["targets"]):
                raise ValueError(f"Step {step}: CE target IDs differ")
            expected = [token for example in reference["examples"] for token in example["target"]]
            if (targets.ndim != 1 or targets.dtype.kind not in "iu"
                or not np.array_equal(targets, expected) or len(reference["examples"]) != 16):
                raise ValueError(f"Step {step}: target IDs do not match the frozen 16 questions")
            a, b = (file["logits"] for file in (left, right))
        if a.ndim != 2 or a.shape != b.shape or a.shape[0] != len(targets) or a.shape[1] == 0:
            raise ValueError(f"Step {step}: logits must have one full-vocabulary row per target")
        if not targets.size or np.any(targets < 0) or np.any(targets >= a.shape[1]):
            raise ValueError(f"Step {step}: target IDs are out of bounds")
        ref_ce = cand_ce = 0.0
        token_errors = []
        for start in range(0, len(targets), 16):
            x, y = (array[start:start + 16].astype(np.float64) for array in (a, b))
            norms = np.linalg.norm(x, axis=1)
            if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(norms == 0):
                raise ValueError(f"Step {step}: invalid logits or zero reference norm")
            idx = (np.arange(len(x)), targets[start:start + len(x)])
            ref_ce += float((np.logaddexp.reduce(x, axis=1) - x[idx]).sum())
            cand_ce += float((np.logaddexp.reduce(y, axis=1) - y[idx]).sum())
            token_errors.extend(np.linalg.norm(x - y, axis=1) / norms)
        if ref_ce <= 0:
            raise ValueError(f"Step {step}: reference CE must be positive")
        ce_error = abs(cand_ce - ref_ce) / ref_ce
        ce_passed = ce_error <= args.limit
        mean_error = float(np.mean(token_errors))
        worst = float(np.max(token_errors))
        logits_passed = (mean_error if args.logits_reduction == "mean" else worst) <= args.limit
        reports.append({"step": step, "questions": 16, "target_tokens": len(targets),
                        "reference_ce": ref_ce / len(targets), "candidate_ce": cand_ce / len(targets),
                        "ce_relative_error": ce_error, "mean_token_logits_relative_l2": mean_error,
                        "p95_token_logits_relative_l2": float(np.quantile(token_errors, 0.95)),
                        "max_token_logits_relative_l2": worst,
                        "ce_passed": ce_passed, "logits_passed": logits_passed,
                        "passed": ce_passed and (args.ce_only or logits_passed)})
    print(json.dumps({"limit": args.limit, "ce_only": args.ce_only,
                      "logits_reduction": args.logits_reduction, "steps": reports}, indent=2))
    if not all(report["passed"] for report in reports):
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("capture")
    run.add_argument("--model", choices=MODELS, required=True)
    run.add_argument("--step", type=int, choices=(0, 1, 2), required=True)
    run.add_argument("--device", choices=("cuda", "npu"), required=True)
    for option in ("checkpoint", "tokenizer", "test", "manifest", "output"):
        run.add_argument(f"--{option}", type=Path, required=True)
    run.set_defaults(handler=capture)
    check = commands.add_parser("compare")
    for option in ("reference", "candidate"):
        check.add_argument(f"--{option}", type=Path, required=True)
    check.add_argument("--limit", type=float, default=0.05)
    check.add_argument("--steps", nargs="+", type=int, choices=(0, 1, 2), default=(1, 2))
    check.add_argument("--logits-reduction", choices=("mean", "max"), default="mean",
                       help="reduce the full-vocabulary relative L2 across answer tokens")
    check.add_argument("--ce-only", action="store_true",
                       help="gate on CE alone and continue reporting measured logits error")
    check.set_defaults(handler=compare)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
