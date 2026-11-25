#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=${1:?pass the model checkpoint}
tokenizer=${2:?pass the starting model checkpoint}
out=${3:?pass the evaluation output path}
env=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/xtuner-gpu
export CUDA_HOME=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/applications/cuda/cuda-12.8
export PATH="$env/bin:$CUDA_HOME/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
test "${#devices[@]}" -eq 8
pids=()
for i in "${!devices[@]}"; do
  shard="$out/shard-$i"
  mkdir -p "$shard"
  if [[ -s "$shard/summary.json" ]]; then continue; fi
  CUDA_VISIBLE_DEVICES="${devices[i]}" VLLM_PORT="$((45000 + 128*i))" \
    "$env/bin/python" "$code/eval_math_gsm8k.py" --model "$model" --tokenizer "$tokenizer" \
    --data "$code/data" --gsm8k-test "$code/data/gsm8k-uniform-1024/test.parquet" \
    --out "$shard" --shards 8 --shard-index "$i" > "$shard/eval.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" -eq 0
"$env/bin/python" - "$out" "$model" "$tokenizer" <<'PY'
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
shards = [json.loads((out / f"shard-{i}" / "summary.json").read_text()) for i in range(8)]
assert all(s["model"] == sys.argv[2] and s["tokenizer"] == sys.argv[3]
           and s["n_samples"] == 8 and s["max_new_tokens"] == 8192 for s in shards)
results = {}
for name, count in {"GSM8K-test": 1319, "MATH-500": 500, "AIME-2026": 30}.items():
    keys = ("correct_completions", "completions", "length_capped", "generated_tokens", "problems")
    totals = {k: sum(s["results"][name][k] for s in shards) for k in keys}
    assert totals["problems"] == count and totals["completions"] == count * 8
    mixed_groups = finished_correct = 0
    for i, shard in enumerate(shards):
        with (out / f"shard-{i}" / f"{name}.jsonl").open() as stream:
            for _ in range(shard["results"][name]["problems"]):
                group = [json.loads(next(stream)) for _ in range(8)]
                assert len({row["problem"] for row in group}) == 1
                hits = sum(row["correct"] for row in group)
                mixed_groups += 0 < hits < 8
                finished_correct += sum(row["correct"] and row["finish_reason"] == "stop" for row in group)
            assert next(stream, None) is None
    totals.update(avg_at_8=totals["correct_completions"] / totals["completions"],
                  mixed_correctness_groups=mixed_groups, finished_correct=finished_correct)
    results[name] = totals
summary = {"model": sys.argv[2], "tokenizer": sys.argv[3], "max_new_tokens": 8192,
           "n_samples": 8, "results": results}
tmp = out / "summary.json.tmp"
tmp.write_text(json.dumps(summary, indent=2) + "\n")
tmp.replace(out / "summary.json")
print(json.dumps(summary), flush=True)
PY
