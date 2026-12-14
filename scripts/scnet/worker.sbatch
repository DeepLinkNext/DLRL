#!/bin/bash -l
#SBATCH --partition=hx1hdnormal
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail

root=${DLRL_SCNET_ROOT:-$HOME/dlrl-bw1000}
model=${1:?model profile}
data=${2:?data directory}
steps=${3:?update steps}
batch=${4:?global batch}
rollouts=${5:?samples per prompt}
tokens=${6:?response token limit}
devices=${7:?allocated DCUs}
shift 7
if [[ -n ${SLURM_ARRAY_TASK_ID:-} ]]; then
    algorithms=(grpo 'reinforce++' dapo dpo)
    algorithm=${algorithms[SLURM_ARRAY_TASK_ID]}
else
    algorithm=${DLRL_SCNET_ALGORITHM:-grpo}
fi

module load apps/apptainer/1.3.4
image=${DLRL_SCNET_IMAGE:-$root/images/vllm-das-0181.sif}
deps=${DLRL_SCNET_DEPS:-$root/deps}
source_dir=$root/src
out=$root/runs/${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}/$model/$algorithm
action=train
if [[ -n ${DLRL_SCNET_EXPORT_DIR:-} ]]; then
    out=$DLRL_SCNET_EXPORT_DIR
    test -f "$out/run-config.json"
    action=export
fi
mkdir -p "$out"
args=(--chip BW1000 --model "$model" --algorithm "$algorithm"
      --checkpoint "$root/models/$model" --out "$out"
      --devices "$devices" --steps "$steps" --batch "$batch" --response-tokens "$tokens")
if [[ $algorithm == dpo ]]; then
    deps=${DLRL_SCNET_DPO_DEPS:-$root/dpo-deps}
    args+=(--pairs "${DLRL_SCNET_PAIRS:-$data/pairs/$model.jsonl}")
else
    args+=(--verl-das "$source_dir/verl-das" --data "$data"
           --mini-batch "$batch" --rollouts "$rollouts" --max-num-seqs 16)
fi

if [[ $model == qwen3-0.6b && $algorithm == grpo ]]; then
    args+=(--no-offload --rollout-memory 0.20)
fi
test -d "$deps"
if [[ $algorithm == dpo ]]; then deps="$deps:${DLRL_SCNET_DEPS:-$root/deps}"; fi
if [[ -n ${DLRL_SCNET_PY_OVERLAY:-} ]]; then
    test -d "$DLRL_SCNET_PY_OVERLAY"
    deps="$DLRL_SCNET_PY_OVERLAY:$deps"
fi
export APPTAINERENV_PYTHONPATH="$deps:$source_dir/verl-das/third_party/Megatron-LM"
export APPTAINERENV_HF_HUB_OFFLINE=1 APPTAINERENV_RAY_DEDUP_LOGS=0 APPTAINERENV_VERL_LOGGING_LEVEL=INFO
# Ray's AMD manager expects HIP_VISIBLE_DEVICES. Keep the Slurm mask in one
# place so verl does not apply a second visibility mask to the same devices.
visible=${HIP_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-${ROCR_VISIBLE_DEVICES:-}}}
if [[ -n $visible ]]; then export APPTAINERENV_HIP_VISIBLE_DEVICES="$visible"; fi
for name in HSA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
    if value=$(printenv "$name"); then export "APPTAINERENV_${name}=$value"; fi
done
binds=(--bind "$root" --bind /dev/shm)
if [[ -d /opt/hyhal ]]; then binds+=(--bind "$(readlink -f /opt/hyhal):/opt/hyhal:ro"); fi
if [[ -n ${DLRL_SCNET_FSDP_PARAM_FILE:-} ]]; then
    test -f "$DLRL_SCNET_FSDP_PARAM_FILE"
    binds+=(--bind "$DLRL_SCNET_FSDP_PARAM_FILE:/usr/local/lib/python3.10/dist-packages/torch/distributed/fsdp/_fully_shard/_fsdp_param.py:ro")
fi
if [[ -n ${DLRL_SCNET_VLLM_TF_BASE_FILE:-} ]]; then
    test -f "$DLRL_SCNET_VLLM_TF_BASE_FILE"
    binds+=(--bind "$DLRL_SCNET_VLLM_TF_BASE_FILE:/usr/local/lib/python3.10/dist-packages/vllm/model_executor/models/transformers/base.py:ro")
fi
exec apptainer exec --cleanenv "${binds[@]}" "$image" \
    bash -c 'export LD_LIBRARY_PATH="/opt/dtk/.hyhal/rocm_smi/lib:$LD_LIBRARY_PATH"; unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES; exec "$@"' _ \
    python -u "$source_dir/ascend/launch.py" "$action" "${args[@]}" "$@"
