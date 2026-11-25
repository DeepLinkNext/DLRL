#!/usr/bin/env bash
set -euo pipefail
code_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=${1:?pass the exact starting checkpoint path}
run=${2:?pass the dedicated DLRL run path}
family=${3:?pass qwen or intern}
algorithm=${4:?pass grpo or reinforce_plus_plus_baseline}
case "$algorithm" in grpo|reinforce_plus_plus_baseline) ;; *) exit 2 ;; esac
model_args=()
case "$family" in
  qwen)
    model_args+=(+actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap='[Qwen3_5DecoderLayer,Qwen3_5VisionBlock]')
    model_args+=(+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.gdn_prefill_backend=triton)
    ;;
  intern)
    model_args+=(actor_rollout_ref.model.trust_remote_code=true data.trust_remote_code=true)
    model_args+=(+actor_rollout_ref.model.override_config.tie_word_embeddings=false)
    model_args+=(++data.apply_chat_template_kwargs.return_dict=false)
    model_args+=(+actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap='[Qwen3DecoderLayer,InternS1VisionLayer]')
    ;;
  *) exit 2 ;;
esac
env_prefix=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/xtuner-gpu
verl_source=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/sunzhichao/code/Vision-OPD
verl_commit=c2e345fcab10c806ba83e2ec6e1e246d73e7aba2
export CUDA_HOME=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/applications/cuda/cuda-12.8
test -x "$CUDA_HOME/bin/nvcc"
export PATH="$env_prefix/bin:$CUDA_HOME/bin:$PATH" PYTHONPATH="$verl_source${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
python="$env_prefix/bin/python"
steps=120
gpus=8
train_dir="$run/resume"
final_dir="$run/final"
test -s "$model/config.json"
test -s "$code_dir/data/math-train.parquet"
test -s "$code_dir/data/math-dev.parquet"
test "$(git -C "$verl_source" rev-parse HEAD)" = "$verl_commit"
mkdir -p "$run"
exec 9>"$run/run.lock"
flock -n 9
"$python" - "$gpus" <<'PY'
import sys
import torch
assert torch.cuda.device_count() == int(sys.argv[1]), torch.cuda.device_count()
assert all(torch.cuda.get_device_capability(i) == (9, 0)
           for i in range(torch.cuda.device_count())), "Hopper GPUs are required"
print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
PY

if [[ ! -f "$run/training.done" ]]; then
  "$python" -m verl.trainer.main_ppo \
    algorithm.adv_estimator="$algorithm" algorithm.use_kl_in_reward=false \
    data.train_files="$code_dir/data/math-train.parquet" \
    data.val_files="$code_dir/data/math-dev.parquet" \
    data.train_batch_size=128 data.max_prompt_length=2048 data.max_response_length=16384 \
    data.filter_overlong_prompts=true data.truncation=error \
    actor_rollout_ref.model.path="$model" actor_rollout_ref.model.use_remove_padding=false \
    +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
    actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss=false \
    actor_rollout_ref.actor.checkpoint.save_contents='[model,optimizer,extra]' \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async \
    "${model_args[@]}" \
    actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
    actor_rollout_ref.rollout.temperature=0.7 actor_rollout_ref.rollout.top_p=0.95 \
    custom_reward_function.path="$code_dir/math_integer_reward.py" custom_reward_function.name=compute_score \
    trainer.logger='[console]' trainer.project_name=DLRL trainer.experiment_name="$family-$algorithm-math-lr1e6" \
    trainer.nnodes=1 trainer.n_gpus_per_node="$gpus" trainer.total_training_steps="$steps" \
    trainer.default_local_dir="$train_dir" trainer.resume_mode=auto trainer.save_freq=20 \
    trainer.max_actor_ckpt_to_keep=1 trainer.val_before_train=true trainer.test_freq=20
  test "$(cat "$train_dir/latest_checkpointed_iteration.txt")" = "$steps"
  test -d "$train_dir/global_step_$steps/actor"
  touch "$run/training.done"
fi

if [[ ! -d "$final_dir" ]]; then
  export_dir=$(mktemp -d "$run/final-merge.XXXXXXXX")
  merge_args=()
  if [[ "$family" == intern ]]; then merge_args+=(--trust-remote-code); fi
  "$python" -m verl.model_merger merge --backend fsdp "${merge_args[@]}" \
    --local_dir "$train_dir/global_step_$steps/actor" --target_dir "$export_dir"
  "$python" - "$export_dir" <<'PY'
from pathlib import Path
from safetensors import safe_open
import sys
root = Path(sys.argv[1])
assert (root / "config.json").is_file(), root
weights = sorted(root.glob("*.safetensors"))
assert weights, root
for weight in weights:
    with safe_open(weight, framework="pt", device="cpu") as handle:
        assert list(handle.keys()), weight
PY
  mv -T "$export_dir" "$final_dir"
fi

if [[ ! -s "$run/final_eval/summary.json" ]]; then
  visible_devices=${CUDA_VISIBLE_DEVICES:-0}
  CUDA_VISIBLE_DEVICES="${visible_devices%%,*}" "$code_dir/run_math_eval.sh" \
    --family "$family" --model "$final_dir" --tokenizer "$model" --data "$code_dir/data" --out "$run/final_eval"
fi

# Delete only this run's resumable state after final weights and evaluation are verified.
test -f "$run/training.done"
test -s "$run/final_eval/summary.json"
if [[ -d "$train_dir" ]]; then
  rm -r -- "$train_dir"
fi
touch "$run/complete.done"
