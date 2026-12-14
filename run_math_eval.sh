#!/usr/bin/env bash
set -euo pipefail
code_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
env_prefix=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/xtuner-gpu
export CUDA_HOME=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/applications/cuda/cuda-12.8
test -x "$CUDA_HOME/bin/nvcc"
export PATH="$env_prefix/bin:$CUDA_HOME/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
nemo="$code_dir/frameworks/envs/dlrl-nemo-rl-v080/actors/nemo_rl.models.generation.vllm.vllm_worker.VllmGenerationWorker"
if [[ -x "$nemo/bin/python" && " $* " == *" --family gemma "* ]]; then
    export CUDA_HOME=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/applications/cuda/cuda-13.0
    export PATH="$nemo/bin:$CUDA_HOME/bin:$PATH"
    export PYTHONPATH="$code_dir/perf-deps/dlrl-math-verify-0.8.0${PYTHONPATH:+:$PYTHONPATH}"
    exec "$nemo/bin/python" "$code_dir/eval_math.py" "$@"
fi
exec "$env_prefix/bin/python" "$code_dir/eval_math.py" "$@"
