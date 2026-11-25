#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
actor_snapshot=${1:?pass a model-only FSDP snapshot}
tokenizer=${2:?pass the starting checkpoint path}
out=${3:?pass the evaluation output directory}
env_prefix=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/xtuner-gpu
verl_source=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/sunzhichao/code/Vision-OPD
export PYTHONPATH="$verl_source${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
python="$env_prefix/bin/python"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
test -s "$actor_snapshot/huggingface/config.json"
test -s "$tokenizer/config.json"
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
test "${#devices[@]}" -eq 8
model="$out/model"
if [[ ! -d "$model" ]]; then
  stage=$(mktemp -d "$out/model-merge.XXXXXXXX")
  CUDA_VISIBLE_DEVICES= "$python" -m verl.model_merger merge --backend fsdp \
    --local_dir "$actor_snapshot" --target_dir "$stage"
  test -s "$stage/config.json"
  compgen -G "$stage/*.safetensors" >/dev/null
  mv -T "$stage" "$model"
fi
mkdir -p "$out/eval8k"
pids=()
for i in "${!devices[@]}"; do
  shard="$out/eval8k/shard-$i"
  mkdir -p "$shard"
  if [[ -s "$shard/summary.json" ]]; then continue; fi
  CUDA_VISIBLE_DEVICES="${devices[i]}" "$code/run_math_eval.sh" \
    --model "$model" --tokenizer "$tokenizer" --data "$code/data" --out "$shard" \
    --shards 8 --shard-index "$i" > "$shard/eval.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" -eq 0
"$python" - "$out/eval8k" <<'PY'
import json, sys
from pathlib import Path
out = Path(sys.argv[1])
shards = [json.loads((out / f"shard-{i}" / "summary.json").read_text()) for i in range(8)]
assert all(s["n_samples"] == 8 and s["max_new_tokens"] == 8192 for s in shards)
results = {}
for benchmark, n in (("MATH-500", 500), ("AIME-2026", 30)):
    keys = ("correct_completions", "completions", "length_capped", "generated_tokens", "problems")
    result = {k: sum(s["results"][benchmark][k] for s in shards) for k in keys}
    assert result["problems"] == n and result["completions"] == 8 * n
    result["avg_at_8"] = result["correct_completions"] / result["completions"]
    results[benchmark] = result
temp = out / "summary.json.tmp"
temp.write_text(json.dumps({"max_new_tokens": 8192, "n_samples": 8, "results": results}, indent=2) + "\n")
temp.replace(out / "summary.json")
print(results, flush=True)
PY
"$code/run_aime_carm_eval_share8.sh" "$model" "$out/eval16k" "$tokenizer"
