#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=${1:?pass the Qwen3.5-4B snapshot}
pairs=${2:?pass the preference JSONL}
out=${3:?pass the dedicated output directory}
shift 3
save_final=${DLRL_DPO_SAVE_FINAL:-0}
requested_steps=${DLRL_DPO_STEPS:-0}
gpus=${DLRL_DPO_GPUS:-4}
[[ "$requested_steps" =~ ^[0-9]+$ ]]
env="$code/frameworks/envs/dlrl-nemo-rl-v080"
source_dir="$code/frameworks/nemo-rl-v0.8.0"
export CUDA_HOME=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/applications/cuda/cuda-13.0
export PATH="$env/bin:$CUDA_HOME/bin:$PATH"
export NEMO_RL_VENV_DIR="$env/actors" UV_CACHE_DIR="$code/frameworks/nemo-uv-cache"
export UV_PYTHON="$env/bin/python" UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=hardlink UV_OFFLINE=1
export XDG_CONFIG_HOME="$code/frameworks/nemo-uv-config"
vendor="$NEMO_RL_VENV_DIR/nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker/lib/python3.13/site-packages/nvidia"
export CUDNN_HOME="$vendor/cudnn"
export LD_LIBRARY_PATH="$vendor/cu13/lib:$CUDNN_HOME/lib:$vendor/nccl/lib:$vendor/nvshmem/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HOME="$code/frameworks/nemo-hf-cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONUNBUFFERED=1
if [[ -n ${DLRL_NEMO_OVERLAY:-} ]]; then
    export PYTHONPATH="$DLRL_NEMO_OVERLAY:$code${PYTHONPATH:+:$PYTHONPATH}"
    export DLRL_TRAIN_LOGITS_DIR="$out/training-logits"
fi
test -f "$env/.dlrl-build-verified"
test -s "$model/config.json"
test -s "$pairs"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9

"$env/driver/bin/python" - "$pairs" "$out" "$save_final" "$requested_steps" "$gpus" <<'PY'
import json
import sys
from pathlib import Path

import torch

gpus = int(sys.argv[5])
assert torch.cuda.device_count() == gpus
assert all(torch.cuda.get_device_capability(i) == (9, 0) for i in range(gpus))
pairs = [json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
assert len({row["id"] for row in pairs}) == len(pairs)
if sys.argv[3] == "1":
    assert len(pairs) >= 8, "Need at least four train and four held-out preference pairs"
    n_train = min(32, (len(pairs) - 4) // 4 * 4)
else:
    assert len(pairs) >= 12
    n_train = 8
if int(sys.argv[4]):
    n_train = int(sys.argv[4]) * 4
    assert len(pairs) >= n_train + 4
out = Path(sys.argv[2])
for name, rows in (("train", pairs[:n_train]), ("dev", pairs[n_train:n_train + 4])):
    formatted = [
        {"context": row["prompt"], "completions": [
            {"rank": 0, "completion": row["chosen"]},
            {"rank": 1, "completion": row["rejected"]},
        ]}
        for row in rows
    ]
    (out / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in formatted))
PY

steps=$(( $(wc -l < "$out/train.jsonl") / 4 ))
checkpoint_args=(checkpointing.enabled=false)
if [[ "$save_final" == 1 ]]; then
    checkpoint_args=(checkpointing.enabled=true "checkpointing.checkpoint_dir=$out/checkpoints"
        checkpointing.keep_top_k=1 "checkpointing.save_period=$steps"
        policy.automodel_cfg.checkpoint.save_consolidated=final)
fi
cd "${DLRL_NEMO_OVERLAY:-$source_dir}"
"$env/driver/bin/python" "$source_dir/examples/run_dpo.py" --config "$source_dir/examples/configs/dpo.yaml" \
  "policy.model_name=$model" "policy.tokenizer.name=$model" \
  policy.train_global_batch_size=4 policy.train_micro_batch_size=1 \
  "policy.max_total_sequence_length=${DLRL_DPO_MAX_LENGTH:-18432}" policy.automodel_cfg.activation_checkpointing=true \
  "cluster.gpus_per_node=$gpus" "dpo.max_num_steps=$steps" dpo.val_global_batch_size=4 dpo.val_batches=1 \
  dpo.val_at_start=false dpo.val_at_end=true "${checkpoint_args[@]}" \
  data.train.dataset_name=PreferenceDataset "+data.train.data_path=$out/train.jsonl" \
  data.validation.dataset_name=PreferenceDataset data.validation.split=train \
  "+data.validation.data_path=$out/dev.jsonl" \
  "logger.log_dir=$out/logs" "$@" 2>&1 | tee "$out/trainer.log"
touch "$out/smoke.done"
