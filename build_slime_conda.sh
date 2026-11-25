#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
prefix="$code/frameworks/envs/dlrl-slime-v032-cu129"
export SLIME_DIR="$code/frameworks/slime-v0.3.2"
export BASE_DIR="$code/frameworks/slime-v0.3.2-conda-sources"
export PIP_CACHE_DIR="$code/frameworks/slime-pip-cache"
export PIP_FIND_LINKS="$code/frameworks/slime-conda-wheels"
export TMPDIR="${DLRL_SLIME_BUILD_TMPDIR:-$code/frameworks/slime-build-tmp}"
export CONDA_PKGS_DIRS="$code/frameworks/slime-conda-pkgs"
export TORCH_CUDA_ARCH_LIST=9.0 MAX_JOBS="${DLRL_SLIME_BUILD_JOBS:-2}"
export PIP_PROGRESS_BAR=off
conda_root=/root/miniconda3
mkdir -p "$TMPDIR"
if [[ -s "$code/frameworks/slime-cargo-home/config.toml" ]]; then
  export CARGO_HOME="$code/frameworks/slime-cargo-home"
fi
test -x "$prefix/bin/python"
test -s "$SLIME_DIR/build_conda.sh"
for repo in sglang Megatron-LM; do test -d "$BASE_DIR/$repo/.git"; done

if [[ -r "$conda_root/etc/profile.d/conda.sh" ]]; then
  set +u
  source "$conda_root/etc/profile.d/conda.sh"
  conda activate "$prefix"
  set -u
else
  [[ "${1:-}" == resume-* ]]
  export CONDA_PREFIX="$prefix" PATH="$prefix/bin:$PATH"
fi
export CUDA_HOME="$prefix"
vendor="$prefix/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="$prefix/lib:$prefix/targets/x86_64-linux/lib:$vendor/cudnn/lib:$vendor/nccl/lib:$vendor/nvshmem/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CPATH="$prefix/targets/x86_64-linux/include${CPATH:+:$CPATH}"
profiler_sdk="$code/frameworks/slime-cuda-profiler-api-12.9.79"
if [[ -f "$profiler_sdk/include/cuda_profiler_api.h" ]]; then
  export CPATH="$profiler_sdk/include:$CPATH"
fi
rdma_sdk="$code/frameworks/slime-rdma-headers"
if [[ -f "$rdma_sdk/include/infiniband/mlx5dv.h" ]]; then
  export CPATH="$rdma_sdk/include:$CPATH"
fi
for component in cublas cudnn cusolver cusparse curand nccl nvshmem nvjitlink cuda_nvrtc; do
  sdk="$vendor/$component"
  if [[ -d "$sdk/include" ]]; then
    export CPATH="$sdk/include:$CPATH"
  fi
done

# Run the pinned upstream build steps against the shared, dedicated prefix.
micromamba() {
  test "$1" = install
  shift
  # Use the 12.9 compiler and headers from Conda. The upstream pip steps
  # provide the pinned cuDNN, cuBLAS, cuSPARSE, cuSOLVER and NCCL runtimes.
  if [[ " $* " == *" cudnn "* ]]; then return; fi
  local args=()
  while (( $# )); do
    case "$1" in
      -n) test "$2" = slime; shift 2 ;;
      cuda=12.9.1) args+=(cuda-nvcc=12.9.86 cuda-cudart-dev=12.9.79 cuda-profiler-api=12.9.79); shift ;;
      nccl) shift ;;
      conda-forge|nvidia|nvidia/label/cuda-12.9.1)
        args+=("https://conda.anaconda.org/$1"); shift ;;
      *) args+=("$1"); shift ;;
    esac
  done
  "$conda_root/bin/conda" install --quiet --use-index-cache --override-channels --prefix "$prefix" "${args[@]}"
}
export -f micromamba
export conda_root prefix
upstream="$SLIME_DIR/build_conda.sh"
run_native_build() {
  fa_wheel=flash_attn-2.8.3+cu12torch2.11cxx11abiTRUE-cp312-cp312-linux_x86_64.whl
  fa_url="https://github.com/lesj0610/flash-attention/releases/download/v2.8.3-cu12-torch2.11/${fa_wheel/+/%2B}"
  fa_source="$fa_url"
  if [[ -f "$PIP_FIND_LINKS/$fa_wheel" ]]; then
    fa_source="file://$PIP_FIND_LINKS/${fa_wheel/+/%2B}"
  fi
  bash -e -s < <(sed -n \
    -e "s|$fa_url|$fa_source|" \
    -e 's/^pip install nvidia-cudnn-cu12==9.16.0.29$/pip install --no-index --no-deps nvidia-cudnn-cu12==9.16.0.29/' \
    -e "s/--parallel 8/--parallel $MAX_JOBS/" \
    -e 's/^NVCC_APPEND_FLAGS="--threads 4"/NVCC_APPEND_FLAGS="--threads 1"/' \
    -e '/^# Keep these in sync with docker\/Dockerfile:/,/^cd \$BASE_DIR/p' \
    -e "$1,\$p" "$upstream")
}
if [[ "${1:-}" == resume-deepep ]]; then
  :
elif [[ "${1:-}" == resume-apex ]]; then
  run_native_build '/^NVCC_APPEND_FLAGS=/'
elif [[ "${1:-}" == resume-te ]]; then
  python -m pip install --no-index --no-deps --find-links "$PIP_FIND_LINKS" \
    apache-tvm-ffi==0.1.11 tilelang==0.1.11
  run_native_build '/^pip install --no-build-isolation "transformer_engine\[pytorch\]==2.16.1"$/'
elif [[ "${1:-}" == resume-python ]]; then
  # Upstream pip resolves these PyTorch dependencies again at its FLA step.
  # Install them from the existing local wheels to prevent repeat downloads.
  python -m pip install --no-index --find-links "$PIP_FIND_LINKS" "torch==2.11.0+cu129"
  run_native_build '/^pip install flash-linear-attention==0.4.2$/'
elif [[ "${1:-}" == resume-cuda12 ]]; then
  # Match the wheel candidates selected by this release's upstream cu129 script.
  python -m pip install --no-index --no-deps --find-links "$PIP_FIND_LINKS" \
    nvidia-cublas-cu12==12.9.3.13 nvidia-cuda-cupti-cu12==12.9.79 \
    nvidia-cuda-nvrtc-cu12==12.9.86 nvidia-cuda-runtime-cu12==12.9.79 \
    nvidia-cudnn-cu12==9.16.0.29 nvidia-cufft-cu12==11.4.1.4 \
    nvidia-cufile-cu12==1.14.1.1 nvidia-curand-cu12==10.3.10.19 \
    nvidia-cusolver-cu12==11.7.5.82 nvidia-cusparse-cu12==12.5.10.65 \
    nvidia-cusparselt-cu12==0.8.1 nvidia-nccl-cu12==2.32.6 \
    nvidia-nvjitlink-cu12==12.9.86 nvidia-nvshmem-cu12==3.8.0 nvidia-nvtx-cu12==12.9.79
  run_native_build '/^pip install cmake ninja$/'
elif [[ "${1:-}" == resume-kernels ]]; then
  python - <<'PY'
from importlib.metadata import version
assert version("torch") == "2.11.0+cu129"
assert version("torchvision") == "0.26.0+cu129"
assert version("torchaudio") == "2.11.0+cu129"
PY
  python -m pip install --no-index --no-deps --force-reinstall \
    "$PIP_FIND_LINKS/sglang_kernel-0.4.4+cu129-cp310-abi3-manylinux2014_x86_64.whl" \
    "$PIP_FIND_LINKS/sgl_deep_gemm-0.1.4+cu129-py3-none-manylinux2014_x86_64.whl"
  bash -e -s < <(sed -n \
    -e '/^# Keep these in sync with docker\/Dockerfile:/,/^cd \$BASE_DIR/p' \
    -e '/^pip uninstall -y \\$/,$p' "$upstream")
else
  bash -e -s < <(sed -n '/^# Keep these in sync with docker\/Dockerfile:/,$p' "$upstream")
fi

# The GLM recipe uses the streaming expert dispatcher from the matching Docker
# build. Build its pinned DeepEP fork against this Conda prefix's PyTorch.
test "$(git -C "$BASE_DIR/DeepEP" rev-parse HEAD)" = 6845ffd9d59126ec0030c13e0e155935a61e5b5a
python -m pip install --no-deps --no-build-isolation "$BASE_DIR/DeepEP"
# TE's wheel loader searches for nvidia/cudart, while CUDA's wheel uses cuda_runtime.
if [[ ! -e "$vendor/cudart" && -f "$vendor/cuda_runtime/lib/libcudart.so.12" ]]; then
  ln -s cuda_runtime "$vendor/cudart"
fi
python - <<'PY'
from dataclasses import is_dataclass
import deep_ep
import megatron.core
import slime
from sglang.srt.server_args import ServerArgs
assert is_dataclass(ServerArgs), "This slime release requires the dataclass ServerArgs API"
print("slime, Megatron Core and SGLang imports succeeded")
PY
touch "$prefix/.dlrl-build-verified"
