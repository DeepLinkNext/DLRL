"""Compare matched Qwen3 GRPO step logs, excluding warmup and the final checkpoint."""
import argparse
import json
from pathlib import Path
import re
import statistics

NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][-+]?\d+)?"
METRIC = re.compile(r"([\w/._-]+):(?:np\.float\d+\()?(" + NUMBER + r")")
KEYS = (
    "perf/total_num_tokens", "response_length/mean", "response_length/clip_ratio",
    "timing_s/step", "timing_s/gen", "timing_s/old_log_prob", "timing_s/update_actor",
    "timing_s/update_weights", "actor/grad_norm", "critic/rewards/mean",
    "actor/perf/max_memory_allocated_gb", "actor/perf/max_memory_reserved_gb", "perf/mfu/actor",
)


def read_steps(log, steps):
    rows = {}
    for line in log.read_text(errors="replace").splitlines():
        if log.suffix == ".jsonl":
            event = json.loads(line)
            if event["step"] in steps and "timing_s/step" in event["data"]:
                rows[event["step"]] = event["data"]
            continue
        match = re.search(r"\bstep:(\d+) -", line)
        if match and int(match[1]) in steps and "timing_s/step:" in line:
            rows[int(match[1])] = {key: float(value) for key, value in METRIC.findall(line[match.end():])}
    if rows.keys() != set(steps):
        raise ValueError(f"{log}: found steps {sorted(rows)}, expected {list(steps)}")
    return rows


def qwen3_linear_parameters(config):
    hidden = config["hidden_size"]
    attention = 2 * hidden * config["head_dim"] * (
        config["num_attention_heads"] + config["num_key_value_heads"]
    )
    mlp = 3 * hidden * config["intermediate_size"]
    return config["num_hidden_layers"] * (attention + mlp) + hidden * config["vocab_size"]


def summarize(rows, parameters, peak):
    measured = {key: statistics.median(row[key] for row in rows.values())
                for key in KEYS if all(key in row for row in rows.values())}
    tokens = sum(row["perf/total_num_tokens"] for row in rows.values())
    step_seconds = sum(row["timing_s/step"] for row in rows.values())
    actor_seconds = sum(row["timing_s/update_actor"] for row in rows.values())
    actor_tflops = 6 * parameters * tokens / actor_seconds / 1e12
    return {
        "steps": rows, "median": measured, "total_training_tokens": tokens,
        "end_to_end_tokens_per_second": tokens / step_seconds,
        "actor_dense_linear_tflops_estimate": actor_tflops,
        "actor_dense_linear_mfu_estimate": actor_tflops / peak,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("tuned", type=Path)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--peak-tflops", type=float, required=True)
    parser.add_argument("--steps", nargs="+", type=int, default=[2, 3])
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if config["model_type"] != "qwen3" or args.peak_tflops <= 0:
        parser.error("expected a dense Qwen3 config and positive BF16 peak")
    params = qwen3_linear_parameters(config)
    base = summarize(read_steps(args.baseline, args.steps), params, args.peak_tflops)
    tuned = summarize(read_steps(args.tuned, args.steps), params, args.peak_tflops)
    print(json.dumps({
        "mfu_basis": "6 × linear parameters × valid tokens / actor update wall time / dense BF16 peak; excludes attention score/value matmuls",
        "peak_bf16_tflops": args.peak_tflops,
        "baseline": base, "tuned": tuned,
        "end_to_end_speedup": tuned["end_to_end_tokens_per_second"] / base["end_to_end_tokens_per_second"],
    }, indent=2))
