#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
checkpoint=${1:?pass the Qwen3.5-4B snapshot}
split=${2:?pass the frozen GSM8K split directory}
out=${3:?pass the output directory}
python=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/xtuner-gpu/bin/python
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader)
[[ -n "$gpu" ]] && ! grep -qv H200 <<< "$gpu"
mkdir -p "$out/gsm8k16-greedy"
[[ ! -f "$out/experiment.complete" ]] || exit 0
sha256sum "$split/"{train,dev,test}.parquet > "$out/inputs.sha256"
grep -q '^dc2d6aa00165b0754f876cea2c015c437df29b365b7976e55d16a87a9bbd8c33 ' "$out/inputs.sha256"
export DLRL_VERL_GPUS=1 DLRL_MATH_STEPS=1 DLRL_MATH_BATCH=8 DLRL_MATH_MINI_BATCH=8 DLRL_MATH_MAX_RESPONSE_LENGTH=4096
export DLRL_VAL_BEFORE_TRAIN=false DLRL_TRAIN_TEST_FREQ=-1 DLRL_EXPORT_ONLY=1
export DLRL_MATH_TRAIN_DATA="$split/train.parquet" DLRL_MATH_DEV_DATA="$split/dev.parquet"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export CUDA_HOME=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/applications/cuda/cuda-12.8
export PATH="${python%/*}:$CUDA_HOME/bin:$PATH"

date -Is | tee "$out/training-started.txt"
bash "$code/run_math_variant_share8.sh" "$checkpoint" "$out" qwen grpo
date -Is | tee "$out/training-ended.txt"
eval_dir="$out/gsm8k16-greedy"
date -Is | tee "$out/eval-started.txt"
for side in initial trained; do
    model="$checkpoint"
    if [[ "$side" == trained ]]; then model="$out/final"; fi
    if [[ ! -s "$eval_dir/$side/summary.json" ]]; then
        "$python" "$code/eval_math.py" --model "$model" --tokenizer "$checkpoint" --data "$split" \
            --benchmark GSM8K-test --gsm8k-subset "$split/test.parquet" --n-samples 1 --greedy \
            --max-tokens 8192 --enforce-eager --out "$eval_dir/$side"
    fi
done
"$python" "$code/compare_gsm8k_subset.py" "$split/test.parquet" "$eval_dir/initial" "$eval_dir/trained" \
    "$eval_dir/comparison.json" --n-samples 1
test -s "$eval_dir/comparison.json"
if [[ -d "$out/resume" ]]; then rm -r -- "$out/resume"; fi
date -Is | tee "$out/experiment.complete"
