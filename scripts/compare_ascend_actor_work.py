"""Compare completed actor updates using one FLOPs and timing convention."""

import argparse
import ast
import json
from pathlib import Path
import re


def updates(path):
    fields = {
        "step": r"\bstep:(\d+)",
        "tokens": r"perf/total_num_tokens:(\d+)",
        "actor_seconds": r"timing_s/update_actor:([\d.eE+-]+)",
        "step_seconds": r"timing_s/step:([\d.eE+-]+)",
        "grad_norm": r"actor/grad_norm:(?:np\.float64\()?([\d.eE+-]+)",
        "framework_mfu": r"perf/mfu/actor:(?:np\.float64\()?([\d.eE+-]+)",
    }
    result = {}
    with path.open(errors="replace") as stream:
        for line in stream:
            if "perf/total_num_tokens:" not in line:
                continue
            row = {}
            for name, pattern in fields.items():
                match = re.search(pattern, line)
                if match:
                    row[name] = (int if name in {"step", "tokens"} else float)(match[1])
            if {"step", "tokens", "actor_seconds"} <= row.keys():
                result[row["step"]] = row
    return sorted(result.values(), key=lambda row: row["step"])


def slime_updates(path):
    lengths = {}
    updates_by_step = {}
    performance = {}
    with path.open(errors="replace") as stream:
        for line in stream:
            if "'rollout/total_lengths':" in line:
                match = re.search(r" - rollout (\d+): (\{.*\})", line)
                if match:
                    lengths[int(match[1])] = ast.literal_eval(match[2])["rollout/total_lengths"]
            elif "'train/global_batch_size':" in line:
                match = re.search(r" - step (\d+): (\{.*\})", line)
                if match:
                    step = int(match[1])
                    metrics = ast.literal_eval(match[2])
                    updates_by_step[step] = (metrics["train/global_batch_size"], metrics["train/grad_norm"])
            elif "'perf/actor_train_tok_per_s':" in line:
                match = re.search(r" - perf (\d+): (\{.*\})", line)
                if match:
                    metrics = ast.literal_eval(match[2])
                    performance[int(match[1])] = metrics
    for step, (batch, grad_norm) in sorted(updates_by_step.items()):
        if step not in lengths or step not in performance:
            raise ValueError(f"slime step {step} lacks length or performance metrics")
        elapsed = performance[step]["perf/actor_train_time"]
        tokens = round(batch * lengths[step])
        if tokens != round(elapsed * performance[step]["perf/actor_train_tok_per_s"]):
            raise ValueError(f"slime step {step} token counts disagree")
        yield {"step": step, "tokens": tokens, "actor_seconds": elapsed, "grad_norm": grad_norm}


def report(rows, flops_per_token, devices, peak_tflops, warmup):
    measured = rows[warmup:]
    flops = sum(row["tokens"] for row in measured) * flops_per_token
    actor_seconds = sum(row["actor_seconds"] for row in measured)
    return {
        "updates": len(rows),
        "measured_updates": len(measured),
        "nonzero_gradient_updates": sum(row.get("grad_norm", 0) > 0 for row in measured),
        "actor_input_tokens": sum(row["tokens"] for row in measured),
        "actor_linear_flops": flops,
        "actor_seconds": actor_seconds,
        "actor_mfu": flops / (devices * peak_tflops * 1e12 * actor_seconds) if actor_seconds else None,
        "peak_tflops_per_device": peak_tflops,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--flops-per-token", type=int, required=True)
    parser.add_argument("--devices", type=int, required=True)
    parser.add_argument("--peak-tflops", type=float, required=True)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--reference-log", type=Path)
    parser.add_argument("--reference-framework", choices=("verl", "slime"), default="verl")
    args = parser.parse_args()
    if min(args.devices, args.flops_per_token, args.peak_tflops) <= 0 or args.warmup < 0:
        parser.error("Invalid device, FLOPs or warmup values")
    rows = updates(args.log)
    summary = report(rows, args.flops_per_token, args.devices, args.peak_tflops, args.warmup)
    if args.reference_log:
        parse_reference = slime_updates if args.reference_framework == "slime" else updates
        reference_tokens = sum(row["tokens"] for row in parse_reference(args.reference_log))
        if reference_tokens == 0:
            parser.error("Reference log has no completed updates")
        summary["reference_actor_input_tokens"] = reference_tokens
        summary["actor_input_budget_at_70_percent"] = reference_tokens * 7 // 10
        reference_flops = reference_tokens * args.flops_per_token
        summary["reference_actor_linear_flops"] = reference_flops
        summary["actor_linear_flops_budget_at_70_percent"] = reference_flops * 7 // 10
        summary["full_run_actor_input_fraction_of_reference"] = (
            sum(row["tokens"] for row in rows) / reference_tokens
        )
    print(json.dumps({"summary": summary, "steps": rows}, indent=2))


if __name__ == "__main__":
    main()
