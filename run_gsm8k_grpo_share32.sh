#!/usr/bin/env bash
set -euo pipefail
code_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=${1:?pass the starting checkpoint}
run=${2:?pass the dedicated output directory}
data=${3:?pass the training parquet}
initial=${4:?pass the completed step-zero evaluation run}
rank=${NODE_RANK:?rjob must set NODE_RANK}
master=${MASTER_ADDR:?rjob must set MASTER_ADDR}
[[ "$rank" =~ ^[0-3]$ ]]
env_prefix=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/xtuner-gpu
verl_source=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/sunzhichao/code/Vision-OPD
export CUDA_HOME=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/applications/cuda/cuda-12.8
export PATH="$env_prefix/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$verl_source${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
ray_port=41829
address="$master:$ray_port"
mkdir -p "$run"
result="$run/distributed-training.exit"

if [[ "$rank" == 0 ]]; then
  trap 'status=$?; printf "%s\n" "$status" > "$result.tmp"; mv -T -- "$result.tmp" "$result"' EXIT
  ray start --head --port="$ray_port" --num-gpus=8 --include-dashboard=false
  export RAY_ADDRESS="$address"
  timeout 300 "$env_prefix/bin/python" - <<'PY'
import time
import ray

ray.init(address="auto")
while len([node for node in ray.nodes() if node["Alive"] and node["Resources"].get("GPU") == 8]) != 4:
    time.sleep(5)
print("Ray ready: 4 nodes with 8 GPUs each", flush=True)
ray.shutdown()
PY
  # The deposited script can carry an isolated name on shared storage.
  DLRL_TRAIN_NODES=4 DLRL_TRAIN_ONLY=1 bash "${DLRL_GSM8K_RUNNER:-$code_dir/run_gsm8k_grpo_share8.sh}" \
    "$model" "$run" qwen grpo 64 "$data" "$initial" 2
else
  for ((attempt=0; attempt<60; attempt++)); do
    if [[ -s "$result" ]]; then exit "$(cat "$result")"; fi
    if timeout 2 bash -c 'exec 3<>"/dev/tcp/$1/$2"' bash "$master" "$ray_port" 2>/dev/null; then
      break
    fi
    sleep 5
  done
  ray start --address="$address" --num-gpus=8
  while [[ ! -s "$result" ]]; do sleep 5; done
  exit "$(cat "$result")"
fi
