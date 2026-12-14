#!/usr/bin/env bash
set -euo pipefail
code_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=${1:?pass the exact starting checkpoint path}
run=${2:?pass the dedicated DLRL run path}
family=${3:?pass qwen, intern, glm, or gpt-oss}
algorithm=${4:?pass grpo or reinforce_plus_plus_baseline}
case "$algorithm" in grpo|reinforce_plus_plus_baseline) ;; *) exit 2 ;; esac
model_args=()
batch_size=128
rollout_tp=1
use_kl_loss=false
attention=sdpa
gpus=${DLRL_VERL_GPUS:-8}
[[ "$gpus" =~ ^(1|2|8)$ ]]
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
  glm)
    rollout_tp=2
    model_args+=(+actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap='[Glm4MoeLiteDecoderLayer]')
    ;;
  gpt-oss)
    attention=eager
    batch_size=32
    rollout_tp=2
    use_kl_loss=true
    model_args+=(+data.apply_chat_template_kwargs.reasoning_effort=medium)
    model_args+=(++data.apply_chat_template_kwargs.return_dict=false)
    model_args+=(actor_rollout_ref.actor.kl_loss_coef=0.001)
    model_args+=(actor_rollout_ref.actor.kl_loss_type=low_var_kl)
    model_args+=(actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1)
    model_args+=(actor_rollout_ref.ref.fsdp_config.param_offload=true)
    model_args+=(+actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap='[GptOssDecoderLayer]')
    model_args+=(+actor_rollout_ref.ref.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap='[GptOssDecoderLayer]')
    ;;
  *) exit 2 ;;
esac
if (( gpus < 8 )); then
  [[ "$family" == qwen || "$family" == intern ]]
  model_args+=(actor_rollout_ref.actor.fsdp_config.param_offload=true actor_rollout_ref.actor.fsdp_config.optimizer_offload=true)
  model_args+=(actor_rollout_ref.actor.use_torch_compile=false actor_rollout_ref.rollout.enforce_eager=true)
fi
env_prefix=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/xtuner-gpu
verl_source=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/sunzhichao/code/Vision-OPD
verl_commit=c2e345fcab10c806ba83e2ec6e1e246d73e7aba2
export CUDA_HOME=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/applications/cuda/cuda-12.8
test -x "$CUDA_HOME/bin/nvcc"
export PATH="$env_prefix/bin:$CUDA_HOME/bin:$PATH" PYTHONPATH="$verl_source${PYTHONPATH:+:$PYTHONPATH}"
if [[ -n ${DLRL_VERL_OVERLAY:-} ]]; then
  export PYTHONPATH="$DLRL_VERL_OVERLAY:$code_dir:$PYTHONPATH"
  export DLRL_TRAIN_LOGITS_DIR="$run/training-logits"
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
python="$env_prefix/bin/python"
steps=${DLRL_MATH_STEPS:-120}
[[ "$steps" =~ ^[1-9][0-9]*$ ]]
batch_size=${DLRL_MATH_BATCH:-$batch_size}
rollout_tp=${DLRL_ROLLOUT_TP:-$rollout_tp}
train_data=${DLRL_MATH_TRAIN_DATA:-$code_dir/data/math-train.parquet}
dev_data=${DLRL_MATH_DEV_DATA:-$code_dir/data/math-dev.parquet}
train_dir="$run/resume"
final_dir="$run/final"
test -s "$model/config.json"
test -s "$train_data"
test -s "$dev_data"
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
    data.train_files="$train_data" \
    data.val_files="$dev_data" \
    data.train_batch_size="$batch_size" data.max_prompt_length=2048 \
    data.max_response_length="${DLRL_MATH_MAX_RESPONSE_LENGTH:-16384}" \
    data.filter_overlong_prompts=true data.truncation=error \
    actor_rollout_ref.model.path="$model" actor_rollout_ref.model.use_remove_padding=false \
    +actor_rollout_ref.model.override_config.attn_implementation="$attention" \
    actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size="${DLRL_MATH_MINI_BATCH:-32}" \
    actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high=0.28 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.actor.use_kl_loss="$use_kl_loss" \
    actor_rollout_ref.actor.checkpoint.save_contents='[model,optimizer,extra]' \
    actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async \
    "${model_args[@]}" \
    actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.tensor_model_parallel_size="$rollout_tp" \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.gpu_memory_utilization="${DLRL_ROLLOUT_MEMORY:-0.45}" \
    actor_rollout_ref.rollout.temperature=0.7 actor_rollout_ref.rollout.top_p=0.95 \
    custom_reward_function.path="$code_dir/math_integer_reward.py" custom_reward_function.name=compute_score \
    trainer.logger='[console]' trainer.project_name=DLRL trainer.experiment_name="$family-$algorithm-math-lr1e6" \
    trainer.nnodes=1 trainer.n_gpus_per_node="$gpus" trainer.total_training_steps="$steps" \
    trainer.default_local_dir="$train_dir" trainer.resume_mode=auto trainer.save_freq=20 \
    trainer.max_actor_ckpt_to_keep=1 "trainer.val_before_train=${DLRL_VAL_BEFORE_TRAIN:-true}" \
    "trainer.test_freq=${DLRL_TRAIN_TEST_FREQ:-20}" 2>&1 | tee "$run/trainer.log"
  test "$(cat "$train_dir/latest_checkpointed_iteration.txt")" = "$steps"
  test -d "$train_dir/global_step_$steps/actor"
  touch "$run/training.done"
fi

if [[ "$family" == intern && ! -d "$final_dir" ]]; then
  flock -u 9
  DLRL_EXPORT_ONLY=1 bash "$code_dir/recover_intern_s1_grpo_final.sh" "$model" "$run" "$steps"
  flock -n 9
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

if [[ ${DLRL_EXPORT_ONLY:-0} == 1 ]]; then
  exit 0
fi

if [[ ! -s "$run/final_eval/summary.json" ]]; then
  visible_devices=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
  IFS=, read -ra eval_devices <<< "$visible_devices"
  CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${eval_devices[*]:0:rollout_tp}")" "$code_dir/run_math_eval.sh" \
    --family "$family" --model "$final_dir" --tokenizer "$model" --data "$code_dir/data" --out "$run/final_eval" \
    --tensor-parallel-size "$rollout_tp"
fi

# Delete only this run's resumable state after final weights and evaluation are verified.
test -f "$run/training.done"
test -s "$run/final_eval/summary.json"
if [[ -d "$train_dir" ]]; then
  rm -r -- "$train_dir"
fi
touch "$run/complete.done"
