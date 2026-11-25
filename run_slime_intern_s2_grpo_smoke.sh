#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=${1:?pass the original Intern-S2-Preview snapshot}
out=${2:?pass the dedicated output directory}
frameworks="$code/frameworks"
source_dir="$frameworks/slime-v0.3.2-intern-s2"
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
export LD_LIBRARY_PATH="$prefix/lib:$prefix/targets/x86_64-linux/lib:$vendor/cudnn/lib:$vendor/nccl/lib:$vendor/nvshmem/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONPATH="$overlay:$source_dir:$megatron${PYTHONPATH:+:$PYTHONPATH}"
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

ref="$out/reference"
if [[ ! -s "$ref/latest_checkpointed_iteration.txt" ]]; then
  stage=$(mktemp -d "$out/reference-build.XXXXXXXX")
  torchrun --nproc-per-node 8 --standalone tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" --hf-checkpoint "$model" --save "$stage"
  test -s "$stage/latest_checkpointed_iteration.txt"
  mv -T "$stage" "$ref"
fi

ray start --head --node-ip-address 127.0.0.1 --num-gpus 8 \
  --disable-usage-stats --dashboard-host=127.0.0.1 --dashboard-port=8265
save_args=()
if [[ ${DLRL_SLIME_SAVE_FINAL:-0} == 1 ]]; then
  save_args=(--save "$out/resume" --save-interval "$rollouts" --save-hf "$out/final")
fi
ray job submit --address=http://127.0.0.1:8265 -- python3 train.py \
  --actor-num-nodes 1 --actor-num-gpus-per-node 8 --colocate \
  "${MODEL_ARGS[@]}" --hf-checkpoint "$model" --ref-load "$ref" --model-name qwen3_5_moe \
  --prompt-data "$train_data" --input-key prompt --label-key label \
  --apply-chat-template --rollout-shuffle --rm-type deepscaler \
  --num-rollout "$rollouts" --rollout-batch-size 32 --n-samples-per-prompt 8 --global-batch-size 256 \
  --rollout-max-response-len 8192 --rollout-temperature 0.7 \
  --advantage-estimator grpo --kl-coef 0.0 --entropy-coef 0.0 \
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
