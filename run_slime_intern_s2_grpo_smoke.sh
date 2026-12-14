#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=${1:?pass the original Intern-S2-Preview snapshot}
out=${2:?pass the dedicated output directory}
frameworks="$code/frameworks"
source_dir=${DLRL_SLIME_SOURCE:-$frameworks/slime-v0.3.2-intern-s2}
prefix="$frameworks/envs/dlrl-slime-v032-cu129"
megatron="$frameworks/slime-v0.3.2-conda-sources/Megatron-LM"
test -f "$prefix/.dlrl-build-verified"
test -s "$model/model.safetensors.index.json"
train_data=${DLRL_SLIME_TRAIN_DATA:-$code/data/math-train-slime.jsonl}
rollouts=${DLRL_SLIME_ROLLOUTS:-3}
overlay=${DLRL_SLIME_OVERLAY:-$frameworks/slime-numpy23-overlay}
test -s "$train_data"
export CUDA_HOME="$prefix"
export PATH="$prefix/bin:$PATH"
vendor="$prefix/lib/python3.12/site-packages/nvidia"
if [[ -f "$vendor/cublas/include/cublasLt.h" ]]; then
  export CPATH="$vendor/cublas/include${CPATH:+:$CPATH}"
fi
if [[ -n ${DLRL_SLIME_CUDA_LIB:-} ]]; then
  test -e "$DLRL_SLIME_CUDA_LIB/libcudart.so"
  export CPATH="$vendor/curand/include${CPATH:+:$CPATH}"
  export LIBRARY_PATH="$DLRL_SLIME_CUDA_LIB${LIBRARY_PATH:+:$LIBRARY_PATH}"
  export LD_LIBRARY_PATH="$DLRL_SLIME_CUDA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
export LD_LIBRARY_PATH="$prefix/lib:$prefix/targets/x86_64-linux/lib:$vendor/cudnn/lib:$vendor/nccl/lib:$vendor/nvshmem/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$overlay:$source_dir:$megatron:$code${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=1 NVSHMEM_DISABLE_NCCL=1
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
cd "$source_dir"
source scripts/models/qwen3.5-35B-A3B.sh
MODEL_ARGS+=(--vocab-size 251392)
python3 - "$model" <<'PY'
import sys
import torch
from transformers import AutoConfig
from slime.backends.megatron_utils.hf_to_megatron import supports_hf_weight_loading

assert torch.cuda.device_count() == 8
assert all(torch.cuda.get_device_capability(rank) == (9, 0) for rank in range(8))
config = AutoConfig.from_pretrained(sys.argv[1], trust_remote_code=True)
assert config.model_type == "intern_s2_preview"
assert config.text_config.vocab_size == 251392
assert supports_hf_weight_loading(sys.argv[1])
PY

ref=${DLRL_SLIME_REF:-$out/reference}
if [[ ! -s "$ref/latest_checkpointed_iteration.txt" ]]; then
  stage=$(mktemp -d "$out/reference-build.XXXXXXXX")
  torchrun --nproc-per-node 8 --standalone tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" --hf-checkpoint "$model" --save "$stage"
  test -s "$stage/latest_checkpointed_iteration.txt"
  mv -T "$stage" "$ref"
fi

ray_address=${DLRL_SLIME_RAY_ADDRESS:-http://127.0.0.1:8265}
if [[ -z ${DLRL_SLIME_RAY_ADDRESS:-} ]]; then
  ray start --head --node-ip-address 127.0.0.1 --num-gpus 8 \
    --disable-usage-stats --dashboard-host=127.0.0.1 --dashboard-port=8265
fi
save_args=()
batch_size=${DLRL_SLIME_BATCH:-32}
estimator=${DLRL_SLIME_ESTIMATOR:-grpo}
objective_args=(--advantage-estimator "$estimator")
if [[ -n ${DLRL_SLIME_REWARD_PATH:-} ]]; then
  objective_args+=(--custom-rm-path "$DLRL_SLIME_REWARD_PATH")
fi
train_env_args=()
if [[ -n ${DLRL_SLIME_TRAIN_OVERLAY:-} ]]; then
  train_pythonpath="$DLRL_SLIME_TRAIN_OVERLAY:$source_dir:$megatron:$code"
  train_env_args=(--train-env-vars "$(python3 -c 'import json, sys; print(json.dumps({"PYTHONPATH": sys.argv[1]}))' "$train_pythonpath")")
fi
if [[ "$estimator" == reinforce_plus_plus_baseline ]]; then
  objective_args+=(--normalize-advantages)
fi
if [[ ${DLRL_SLIME_DAPO:-0} == 1 ]]; then
  objective_args+=(--calculate-per-token-loss --eps-clip 0.2 --eps-clip-high 0.28
    --over-sampling-batch-size "$((batch_size * 2))"
    --dynamic-sampling-filter-path slime.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std
    --custom-rm-path record_slime_logits.dapo_reward)
fi
if [[ ${DLRL_SLIME_SAVE_FINAL:-0} == 1 ]]; then
  save_args=(--save "$out/resume" --save-interval "${DLRL_SLIME_SAVE_INTERVAL:-$rollouts}" --save-hf "$out/final")
fi
ray job submit --address="$ray_address" -- env "PYTHONPATH=$PYTHONPATH" \
  "DLRL_SLIME_SOURCE=$source_dir" "DLRL_TRAIN_SECONDS=${DLRL_TRAIN_SECONDS:-18000}" \
  "$prefix/bin/python" "${DLRL_SLIME_TRAIN_ENTRY:-train.py}" \
  --actor-num-nodes "${DLRL_SLIME_NODES:-1}" --actor-num-gpus-per-node 8 --colocate \
  "${MODEL_ARGS[@]}" --hf-checkpoint "$model" --ref-load "$ref" --model-name qwen3_5_moe \
  --prompt-data "$train_data" --input-key prompt --label-key label \
  --apply-chat-template --rollout-shuffle --rm-type deepscaler \
  --num-rollout "$rollouts" --rollout-batch-size "$batch_size" --n-samples-per-prompt 8 --global-batch-size "$((batch_size * 8))" \
  --rollout-max-response-len 8192 --rollout-temperature 0.7 \
  "${objective_args[@]}" "${train_env_args[@]}" --kl-coef 0.0 --entropy-coef 0.0 \
  --tensor-model-parallel-size 2 --sequence-parallel --pipeline-model-parallel-size 1 \
  --context-parallel-size 1 --expert-model-parallel-size 8 --expert-tensor-parallel-size 1 \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --use-dynamic-batch-size --max-tokens-per-gpu 16384 \
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 \
  --adam-beta1 0.9 --adam-beta2 0.98 --optimizer-cpu-offload \
  --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer \
  --rollout-num-gpus-per-engine 8 --sglang-mem-fraction-static 0.60 \
  --attention-dropout 0.0 --hidden-dropout 0.0 --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 --attention-backend flash \
  --moe-token-dispatcher-type flex --moe-enable-deepep "${save_args[@]}" 2>&1 | tee "$out/trainer.log"
touch "$out/smoke.done"
