#!/usr/bin/env bash
set -euo pipefail
framework=$1 stage=$2 previous=$3 assets=$4 out=$5
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec > >(tee "$out/worker.log") 2>&1
trap 'status=$?; printf "%s\n" "$status" > "$out/job.exit.tmp"; mv -T "$out/job.exit.tmp" "$out/job.exit"' EXIT
if [[ ! -s "$previous/final/model.safetensors.index.json" ]]; then
    test "$(<"$previous/training.exit")" = 0
fi
if [[ "$framework" == nemo && -s "$previous/final/model.safetensors.index.json" ]]; then
    ln -s "$previous/final" "$out/final"
elif [[ "$framework" == nemo ]]; then
    shards="$previous/resume/step_114/policy/weights/model"
    work="$out/weight-source"
    mkdir -p "$work"
    ln -s "$shards/.hf_metadata" "$work/.hf_metadata"
    for shard in "$shards"/shard-*.safetensors; do ln -s "$shard" "$work/"; done
    bash "$code/consolidate_nemo_policy.sh" "$stage" "$assets/model" "$work" "$out"
    mv "$work/consolidated" "$out/final"
    install -m 644 "$assets/model/config.json" "$out/final/config.json"
else
    test -s "$previous/final/model.safetensors"
    ln -s "$previous/final" "$out/final"
fi
test -s "$out/final/model.safetensors.index.json" || test -s "$out/final/model.safetensors"
prefix="$stage/frameworks/envs/dlrl-slime-v032-cu129"
vendor="$prefix/lib/python3.12/site-packages/nvidia"
export PATH="$prefix/bin:$PATH" CUDA_HOME="$prefix"
export LD_LIBRARY_PATH="$prefix/lib:$prefix/targets/x86_64-linux/lib:$vendor/cudnn/lib:$vendor/nccl/lib:$vendor/nvshmem/lib:$stage/slime-cuda-lib:$vendor/cuda_runtime/lib"
export CPATH="$vendor/curand/include:$vendor/cublas/include${CPATH:+:$CPATH}"
export LIBRARY_PATH="$stage/slime-cuda-lib:$vendor/cuda_runtime/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export PYTHONPATH="$stage/frameworks/slime-numpy23-overlay:$assets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
original=/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub/models--internlm--Intern-S2-Preview/snapshots/4f57cab513689b089019fce4ad24e26520df183c
bash "$assets/run-evaluation.sh" "$original" "$out" 2>&1 | tee "$out/eval.log"
test -s "$out/aime2026/comparison.json"
date -Is > "$out/experiment.complete"
