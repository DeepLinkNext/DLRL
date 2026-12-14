#!/usr/bin/env bash
set -euo pipefail

action=$1 model=$2 out=$3 gpus=$4 data=$5
code="$out/eval"
prefix=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao
python="$prefix/envs/xtuner-gpu/bin/python"
export CUDA_HOME="$prefix/applications/cuda/cuda-12.8"
export PATH="${python%/*}:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$code/frameworks/verl-0.9.1:$code/perf-deps/dapo-v091-transfer:$code/ascend"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export DLRL_ASCEND_METRICS="$out"
if [[ "$action" == check ]]; then
    test -x "$python"
    test -s "$code/run_math_dapo_smoke.sh"
    test -s "$code/math_integer_reward.py"
    test -s "$code/frameworks/verl-0.9.1/verl/trainer/main_ppo.py"
    test -d "$code/perf-deps/dapo-v091-transfer"
    exit 0
fi
[[ "$action" == run ]]

"$python" - "$out/verl-v1-metrics" <<'PY'
from pathlib import Path
import sys
from instrument_verl import create_overlay, edit, replace_once

overlay = Path(sys.argv[1])
create_overlay(overlay)

def decoder_source(source):
    source = replace_once(
        source,
        '    if self.layer_type == "linear_attention":\n',
        '    # Transformers exposes this as block_type on recent versions.\n'
        '    block_type = getattr(self, "block_type", None) or self.layer_type\n'
        '    if block_type == "linear_attention":\n',
    )
    return replace_once(source, '    elif self.layer_type == "full_attention":\n',
                        '    elif block_type == "full_attention":\n')

edit(overlay / "verl/models/transformers/qwen3_5.py", decoder_source)
PY
export PYTHONPATH="$out/verl-v1-metrics:$PYTHONPATH"
export DLRL_VERL_V1_OVERLAY="$out/verl-v1-metrics"
export DLRL_DAPO_RESPONSE_LENGTH=2048 DLRL_DAPO_OVERLONG_BUFFER=384
bash -x "$code/run_math_dapo_smoke.sh" "$model" "$out/resume" \
    "data.train_files=$data/train.parquet" "data.val_files=$data/dev.parquet" \
    data.shuffle=false data.seed=42 data.train_batch_size=8 data.max_response_length=2048 \
    actor_rollout_ref.actor.optim.lr=2e-6 actor_rollout_ref.actor.ppo_mini_batch_size=8 \
    actor_rollout_ref.actor.checkpoint.save_contents='[model,optimizer,extra]' \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.50 \
    "trainer.n_gpus_per_node=$gpus" trainer.total_training_steps=2 trainer.save_freq=2 \
    trainer.max_actor_ckpt_to_keep=1 trainer.val_before_train=false trainer.test_freq=-1 \
    "trainer.rollout_data_dir=$out/rollouts" 2>&1 | tee "$out/trainer.log"
test "$(cat "$out/resume/latest_checkpointed_iteration.txt")" = 2
export_path=$(mktemp -d "$out/final-merge.XXXXXXXX")
"$python" -m verl.model_merger merge --backend fsdp \
    --local_dir "$out/resume/global_step_2/actor" --target_dir "$export_path" \
    2>&1 | tee "$out/export.log"
test -s "$export_path/config.json"
compgen -G "$export_path/*.safetensors" >/dev/null
mv -T -- "$export_path" "$out/final"
