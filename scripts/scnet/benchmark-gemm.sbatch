#!/bin/bash -l
#SBATCH --partition=hx1hdnormal
#SBATCH --job-name=bw-bf16-gemm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=dcu:Hygon:1
#SBATCH --time=00:08:00
set -euo pipefail

root=${DLRL_SCNET_ROOT:-$HOME/dlrl-bw1000}
module load apps/apptainer/1.3.4
export APPTAINERENV_HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-${ROCR_VISIBLE_DEVICES:-0}}}"
exec apptainer exec --cleanenv --bind "$root" --bind "$(readlink -f /opt/hyhal):/opt/hyhal:ro" \
    "${DLRL_SCNET_IMAGE:-$root/images/vllm-das-0181.sif}" \
    bash -c 'export LD_LIBRARY_PATH="/opt/dtk/.hyhal/rocm_smi/lib:$LD_LIBRARY_PATH"; unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES; exec python -u "$1"' \
    _ "$root/scnet/benchmark-gemm.py"
