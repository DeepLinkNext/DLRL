#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
stage=${1:?pass the pinned Hopper staging directory}
out=${2:?pass the run directory}
task=${3:?pass math or code}
nodes=${4:?pass the node count}
rank=${NODE_RANK:?rjob must set NODE_RANK}
master=${MASTER_ADDR:?rjob must set MASTER_ADDR}
(( rank >= 0 && rank < nodes ))
model=/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--internlm--Intern-S2-Preview/snapshots/4f57cab513689b089019fce4ad24e26520df183c
reference="/mnt/shared-storage-user/gpfs1-agent-rl/jitao/ckpts/DLRL/intern-s2-preview/math/gsm8k-short-v1-grpo/reference"
prefix="$stage/frameworks/envs/dlrl-slime-v032-cu129"
vendor="$prefix/lib/python3.12/site-packages/nvidia"
export PATH="$prefix/bin:$PATH" CUDA_HOME="$prefix"
export LD_LIBRARY_PATH="$prefix/lib:$prefix/targets/x86_64-linux/lib:$vendor/cudnn/lib:$vendor/nccl/lib:$vendor/nvshmem/lib:$stage/slime-cuda-lib:$vendor/cuda_runtime/lib:$stage/frameworks/slime-conda-pkgs/libnpp-12.4.1.87-0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CPATH="$vendor/curand/include:$vendor/cublas/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$stage/slime-cuda-lib:$vendor/cuda_runtime/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export DLRL_SLIME_SOURCE="$stage/slime-intern-s2-overlay-ce-v1"
export PYTHONPATH="$stage/frameworks/slime-numpy23-overlay:$DLRL_SLIME_SOURCE:$stage/frameworks/slime-v0.3.2-conda-sources/Megatron-LM:$code"
export CUDA_DEVICE_MAX_CONNECTIONS=1 NVSHMEM_DISABLE_NCCL=1
if [[ "$task" == code ]]; then
    export DLRL_TACO_JUDGE="$code/judge"
    export DLRL_SLIME_REWARD_PATH=taco_reward.reward
fi

mkdir -p "$out"
result="$out/job.exit"
train_result="$out/training.exit"
ray_port=43187
object_store_memory=34359738368
address="$master:$ray_port"
if (( rank > 0 )); then
    for ((attempt=0; attempt<120; attempt++)); do
        if [[ -s "$result" ]]; then exit "$(cat "$result")"; fi
        if [[ -s "$out/ray-head.ready" ]]; then break; fi
        sleep 3
    done
    test -s "$out/ray-head.ready"
    ray start --address="$address" --num-gpus=8 --object-store-memory="$object_store_memory" --disable-usage-stats
    while [[ ! -s "$train_result" && ! -s "$result" ]]; do sleep 5; done
    ray stop --force || true
    if [[ -s "$train_result" ]]; then exit "$(cat "$train_result")"; fi
    exit "$(cat "$result")"
fi

exec > >(tee "$out/worker.log") 2>&1
trap 'status=$?; printf "%s\n" "$status" > "$result.tmp"; mv -T "$result.tmp" "$result"' EXIT
test -s "$reference/latest_checkpointed_iteration.txt"
test -s "$model/config.json"
if [[ "$task" == code ]]; then test -f "$DLRL_TACO_JUDGE/ready"; fi
(cd -- "$code" && sha256sum --check --quiet inputs.sha256)
ray start --head --port="$ray_port" --num-gpus=8 --object-store-memory="$object_store_memory" --disable-usage-stats \
    --dashboard-host=127.0.0.1 --dashboard-port=8265
printf '%s\n' "$address" > "$out/ray-head.ready"
timeout 360 "$prefix/bin/python" - "$address" "$nodes" <<'PY'
import sys
import time
import ray

ray.init(address=sys.argv[1])
while sum(node["Alive"] and node["Resources"].get("GPU") == 8 for node in ray.nodes()) != int(sys.argv[2]):
    time.sleep(3)
print(f"DLRL Ray ready: {sys.argv[2]} nodes x 8 GPUs", flush=True)
ray.shutdown()
PY

export DLRL_SLIME_NODES="$nodes"
export DLRL_SLIME_RAY_ADDRESS=http://127.0.0.1:8265
export DLRL_SLIME_TRAIN_ENTRY="$code/slime_walltime.py"
export DLRL_SLIME_CUDA_LIB="$stage/slime-cuda-lib"
export DLRL_SLIME_TRAIN_OVERLAY="$stage/frameworks/slime-numpy1-arrow20-overlay"
export DLRL_SLIME_REF="$reference"
export DLRL_SLIME_TRAIN_DATA="$code/train.slime.jsonl"
export DLRL_SLIME_BATCH=32 DLRL_SLIME_ROLLOUTS=256 DLRL_SLIME_SAVE_FINAL=1 DLRL_SLIME_SAVE_INTERVAL=10
export DLRL_TRAIN_SECONDS=18000
date -Iseconds > "$out/trainer-launch.txt"
bash -x "$code/run_slime_intern_s2_grpo_smoke.sh" "$model" "$out"
test -s "$out/final/config.json"
printf '0\n' > "$train_result.tmp"
mv -T "$train_result.tmp" "$train_result"
ray stop --force || true

bash "$code/run-evaluation.sh" "$model" "$out"
rm -r -- "$out/resume"
date -Iseconds > "$out/experiment.complete"
