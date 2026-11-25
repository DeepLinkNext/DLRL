#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=${1:?pass Qwen3.5-4B snapshot}
out=${2:?pass output directory}
data=${3:-$code/data/math-train.parquet}
env_prefix=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/xtuner-gpu
export CUDA_HOME=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/applications/cuda/cuda-12.8
export PATH="$env_prefix/bin:$CUDA_HOME/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
case ${DLRL_PREFERENCE_GPUS:-4} in
  1) default_devices=0 ;;
  2) default_devices=0,1 ;;
  4) default_devices=0,1,2,3 ;;
  *) exit 2 ;;
esac
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-$default_devices}"
shards=${#devices[@]}
[[ "$shards" =~ ^[124]$ ]]
pids=()
for i in "${!devices[@]}"; do
  if [[ -f "$out/pairs-$i.jsonl" ]]; then continue; fi
  CUDA_VISIBLE_DEVICES="${devices[i]}" VLLM_PORT="$((42000 + 128*i))" \
    "$env_prefix/bin/python" "$code/generate_math_preferences.py" \
    --model "$model" --data "$data" --out "$out/pairs-$i.jsonl" \
    --shards "$shards" --shard-index "$i" >"$out/shard-$i.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
test "$failed" -eq 0
for i in "${!devices[@]}"; do
  cat "$out/pairs-$i.jsonl"
done >"$out/train.jsonl.tmp"
test -s "$out/train.jsonl.tmp"
mv -T "$out/train.jsonl.tmp" "$out/train.jsonl"
wc -l "$out/train.jsonl"
