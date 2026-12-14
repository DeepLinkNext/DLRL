#!/bin/bash -l
#SBATCH --partition=hx1hdnormal
#SBATCH --job-name=bw-verl-env
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=12
#SBATCH --gres=dcu:Hygon:1
#SBATCH --time=00:15:00
set -euo pipefail

root=${DLRL_SCNET_ROOT:-$HOME/dlrl-bw1000}
image=${DLRL_SCNET_IMAGE:-$root/images/vllm-das-0181.sif}
vendor=$root/src/verl-das
module load apps/apptainer/1.3.4
export APPTAINERENV_PYTHONPATH="${DLRL_SCNET_DEPS:-$root/deps}:$vendor:$vendor/third_party/verl:$vendor/third_party/Megatron-LM"
export APPTAINERENV_HF_HUB_OFFLINE=1
export APPTAINERENV_DLRL_CHECK_TRAINING=${DLRL_SCNET_CHECK_TRAINING:-1}
for name in HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES HSA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
    if value=$(printenv "$name"); then export "APPTAINERENV_${name}=$value"; fi
done
binds=(--bind "$root")
if [[ -d /opt/hyhal ]]; then binds+=(--bind "$(readlink -f /opt/hyhal):/opt/hyhal:ro"); fi
apptainer exec --cleanenv "${binds[@]}" "$image" \
    bash -c 'export LD_LIBRARY_PATH="/opt/dtk/.hyhal/rocm_smi/lib:$LD_LIBRARY_PATH"; exec "$@"' _ python -u - <<'PY'
import importlib.util
import os
import torch
import vllm
from vllm.platforms import current_platform
print("DAS runtime", torch.__version__, torch.version.hip, vllm.__version__)
assert torch.version.hip and torch.cuda.device_count() == 1
assert current_platform.is_rocm()
x = torch.ones((64, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
y = x @ x
y.sum().backward()
assert y[0, 0].item() == 64 and x.grad[0, 0].item() == 128
print("DAS torch BF16 forward/backward passed")
if os.environ["DLRL_CHECK_TRAINING"] == "1":
    import verl
    from hcu_verl import verl_adaptor

    assert verl.__version__ == "0.9.0"
    assert importlib.util.find_spec("transfer_queue") is not None
    print("verl-das import passed", verl.__version__, verl.__file__)
PY
