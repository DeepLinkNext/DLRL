#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
prefix=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao
conda_env="$code/frameworks/envs/dlrl-nemo-rl-v080"
source_dir="$code/frameworks/nemo-rl-v0.8.0"
export CUDA_HOME="$prefix/applications/cuda/cuda-13.0"
export PATH="$conda_env/bin:$CUDA_HOME/bin:$PATH"
export UV_PYTHON="$conda_env/bin/python" UV_PYTHON_DOWNLOADS=never
export UV_CACHE_DIR="$code/frameworks/nemo-uv-cache"
export TMPDIR="$code/frameworks/nemo-build-tmp"
export XDG_CONFIG_HOME="$code/frameworks/nemo-uv-config"
export UV_PROJECT_ENVIRONMENT="$conda_env/driver"
export NEMO_RL_VENV_DIR="$conda_env/actors"
policy_env="$NEMO_RL_VENV_DIR/nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker"
policy_vendor="$policy_env/lib/python3.13/site-packages/nvidia"
export CUDNN_HOME="$policy_vendor/cudnn"
export CUDNN_PATH="$CUDNN_HOME"
export CPATH="$CUDA_HOME/include/cccl:$policy_vendor/nccl/include:$CUDNN_HOME/include${CPATH:+:$CPATH}"
# Link on CPU workers against the toolkit stub. GPU jobs load the real driver.
export LIBRARY_PATH="$CUDA_HOME/lib64/stubs:$policy_vendor/nccl/lib:$CUDNN_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export UV_LINK_MODE=hardlink UV_NO_PROGRESS=1 TORCH_CUDA_ARCH_LIST=9.0
export FLASH_ATTN_CUDA_ARCHS=90 NVTE_CUDA_ARCHS=90
export MAX_JOBS="${DLRL_NEMO_BUILD_JOBS:-3}" UV_CONCURRENT_BUILDS="${UV_CONCURRENT_BUILDS:-1}"
unset NRL_CONTAINER NEMO_RL_PY_EXECUTABLES_SYSTEM NVSHMEM_DIR
mkdir -p "$TMPDIR" "$XDG_CONFIG_HOME"
cd "$source_dir"
test -x "$UV_PYTHON"
test -x "$CUDA_HOME/bin/nvcc"
wheelhouse="$code/frameworks/nemo-locked-wheelhouse"
seed_cuda_wheels() {
  uv pip install --python "$1" --no-index --no-deps --find-links "$wheelhouse" \
    nvidia-cublas==13.5.1.27 nvidia-cudnn-cu13==9.20.0.48 nvidia-cufft==12.0.0.61 \
    nvidia-cusolver==12.0.4.66 nvidia-nccl-cu13==2.30.7
}
# The Gemma DAPO recipe uses synchronous vLLM and keeps TransferQueue off.
workers=(AutomodelPolicyWorker VllmGenerationWorker)
if compgen -G "$wheelhouse/nvidia_cudnn_cu13-9.20.0.48-*.whl" >/dev/null; then
  uv venv --allow-existing "$UV_PROJECT_ENVIRONMENT"
  seed_cuda_wheels "$UV_PROJECT_ENVIRONMENT/bin/python"
fi
uv sync --locked --no-dev
if compgen -G "$wheelhouse/nvidia_cudnn_cu13-9.20.0.48-*.whl" >/dev/null; then
  worker_envs=$("$UV_PROJECT_ENVIRONMENT/bin/python" - "${workers[@]}" <<'PY'
import sys

from nemo_rl.distributed.ray_actor_environment_registry import ACTOR_ENVIRONMENT_REGISTRY

for name, command in ACTOR_ENVIRONMENT_REGISTRY.items():
    if command.startswith("uv") and name.rsplit(".", 1)[-1] in sys.argv[1:]:
        print(name)
PY
)
  while IFS= read -r worker; do
    test -n "$worker"
    venv="$NEMO_RL_VENV_DIR/$worker"
    uv venv --allow-existing "$venv"
    seed_cuda_wheels "$venv/bin/python"
    if [[ "$worker" == *.AutomodelPolicyWorker ]] &&
      compgen -G "$wheelhouse/transformer_engine_cu13-2.18.0-*.whl" >/dev/null &&
      compgen -G "$wheelhouse/nvidia_cutlass_dsl_libs_cu12-4.6.0-*.whl" >/dev/null; then
      uv pip install --python "$venv/bin/python" --no-index --no-deps --find-links "$wheelhouse" \
        transformer-engine-cu13==2.18.0 nvidia-cutlass-dsl-libs-cu12==4.6.0
    fi
    if [[ "$worker" == *.AutomodelPolicyWorker ]] &&
      compgen -G "$wheelhouse/flash_attn-2.8.1-*.whl" >/dev/null; then
      uv --no-config pip install --python "$venv/bin/python" --no-index --no-deps \
        --find-links "$wheelhouse" flash-attn==2.8.1
    fi
    if [[ "$worker" != *.AutomodelPolicyWorker ]] &&
      compgen -G "$wheelhouse/flashinfer_cubin-0.6.18-*.whl" >/dev/null &&
      compgen -G "$wheelhouse/flashinfer_jit_cache-0.6.18+cu130-*.whl" >/dev/null &&
      compgen -G "$wheelhouse/vllm-0.29.0-*.whl" >/dev/null; then
      uv pip install --python "$venv/bin/python" --no-index --no-deps --find-links "$wheelhouse" \
        flashinfer-cubin==0.6.18 flashinfer-jit-cache==0.6.18+cu130 vllm==0.29.0
      if compgen -G "$wheelhouse/nvidia_nvvm-13.4.92-*.whl" >/dev/null; then
        uv pip install --python "$venv/bin/python" --no-index --no-deps --find-links "$wheelhouse" \
          nvidia-cutlass-dsl-libs-cu12==4.6.2 nvidia-cutlass-dsl-libs-cu13==4.6.2 \
          nvidia-nvvm==13.4.92 nvidia-cuda-nvcc==13.4.92
      fi
    fi
  done <<< "$worker_envs"
fi
uv run --locked --no-sync python -m nemo_rl.utils.prefetch_venvs "${workers[@]}"
uv run --locked --no-sync python examples/run_grpo.py --help
touch "$conda_env/.dlrl-build-verified"
