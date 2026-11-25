#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=${1:?pass the model snapshot}
out=${2:?pass the output folder}
tokenizer=${3:-$model}
env_prefix=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/xtuner-gpu
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
test "${#devices[@]}" -eq 8
pids=()
for i in "${!devices[@]}"; do
  shard="$out/shard-$i"
  mkdir -p "$shard"
  if [[ -s "$shard/summary.json" ]]; then continue; fi
  CUDA_VISIBLE_DEVICES="${devices[i]}" VLLM_PORT="$((43000 + 128*i))" \
    "$code/run_math_eval.sh" --model "$model" --tokenizer "$tokenizer" \
    --data "$code/data" --out "$shard" --benchmark AIME-2026 --n-samples 16 --max-tokens 16384 \
    --shards 8 --shard-index "$i" --enforce-eager > "$shard/eval.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" -eq 0
"$env_prefix/bin/python" - "$out" <<'PY'
import json
from pathlib import Path
import sys
out = Path(sys.argv[1])
shards = [json.loads((out / f"shard-{i}" / "summary.json").read_text()) for i in range(8)]
scores = [shard["results"]["AIME-2026"] for shard in shards]
keys = ("correct_completions", "completions", "length_capped", "generated_tokens", "problems")
totals = {key: sum(score[key] for score in scores) for key in keys}
assert totals["problems"] == 30 and totals["completions"] == 480, totals
totals["avg_at_16"] = totals["correct_completions"] / totals["completions"]
tmp = out / "summary.json.tmp"
tmp.write_text(json.dumps({"model": shards[0]["model"], "max_new_tokens": 16384,
                           "n_samples": 16, "results": {"AIME-2026": totals}}, indent=2) + "\n")
tmp.replace(out / "summary.json")
print(totals, flush=True)
PY
