#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=${1:?pass the GLM-4.7-Flash snapshot}
out=${2:?pass the run output directory}
source_dir="$code/frameworks/slime-v0.3.2"
test -d /root/Megatron-LM
test -s "$model/config.json"
test -s "$code/data/math-train-slime.jsonl"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9
export PYTHONPATH="$source_dir:/root/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export CUDA_DEVICE_MAX_CONNECTIONS=1 NVSHMEM_DISABLE_NCCL=1
cd "$source_dir"
source scripts/models/glm4.7-30B-A3B.sh
python3 - <<'PY'
import megatron.core
import sglang
import slime
import torch
assert torch.cuda.device_count() == 8
assert all('H200' in torch.cuda.get_device_name(i) for i in range(8))
PY
ref=${3:-"$out/reference"}
if [[ ! -s "$ref/latest_checkpointed_iteration.txt" ]]; then
  stage=$(mktemp -d "$out/reference-build.XXXXXXXX")
  torchrun --nproc-per-node 8 --standalone tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" --hf-checkpoint "$model" --save "$stage"
  test -s "$stage/latest_checkpointed_iteration.txt"
  mv -T "$stage" "$ref"
fi
ray start --head --node-ip-address 127.0.0.1 --num-gpus 8 \
  --disable-usage-stats --dashboard-host=127.0.0.1 --dashboard-port=8265
ray job submit --address=http://127.0.0.1:8265 -- python3 train.py \
  --actor-num-nodes 1 --actor-num-gpus-per-node 8 --colocate \
  "${MODEL_ARGS[@]}" --hf-checkpoint "$model" --ref-load "$ref" \
  --prompt-data "$code/data/math-train-slime.jsonl" --input-key prompt --label-key label \
  --apply-chat-template --rollout-shuffle --rm-type deepscaler \
  --num-rollout 3 --rollout-batch-size 32 --n-samples-per-prompt 8 --global-batch-size 256 \
  --rollout-max-response-len 16384 --rollout-temperature 0.7 \
  --advantage-estimator grpo --kl-coef 0.0 --entropy-coef 0.0 \
  --tensor-model-parallel-size 2 --sequence-parallel --pipeline-model-parallel-size 2 \
  --context-parallel-size 2 --expert-model-parallel-size 8 --expert-tensor-parallel-size 1 \
  --decoder-last-pipeline-num-layers 23 \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --use-dynamic-batch-size --max-tokens-per-gpu 32768 \
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 \
  --adam-beta1 0.9 --adam-beta2 0.98 --optimizer-cpu-offload \
  --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer \
  --rollout-num-gpus-per-engine 8 --sglang-mem-fraction-static 0.7 \
  --sglang-enable-dp-attention --sglang-dp-size 8 --sglang-enable-dp-lm-head \
  --sglang-moe-dense-tp-size 1 --sglang-cuda-graph-max-bs-decode 64 \
  --attention-dropout 0.0 --hidden-dropout 0.0 --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 --attention-backend flash \
  --moe-token-dispatcher-type flex --moe-enable-deepep \
  --mtp-num-layers 1 --enable-mtp-training --mtp-loss-scaling-factor 0.2 2>&1 | tee "$out/trainer.log"
touch "$out/smoke.done"
