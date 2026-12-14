#!/usr/bin/env bash
set -euo pipefail

code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=${1:?pass the Qwen3.5-4B checkpoint path}
out=${2:?pass the dedicated DAPO output path}
shift 2
prefix=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao
env="$prefix/envs/xtuner-gpu"
export CUDA_HOME="$prefix/applications/cuda/cuda-12.8"
export PATH="$env/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="${DLRL_VERL_V1_OVERLAY:+$DLRL_VERL_V1_OVERLAY:}$code/frameworks/verl-0.9.1:$code/perf-deps/dapo-v091-transfer${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false

exec "$env/bin/python" -m verl.trainer.main_ppo \
  trainer.use_v1=true trainer.v1.trainer_mode=sync \
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false \
  algorithm.filter_groups.enable=true algorithm.filter_groups.metric=acc \
  data.train_files="$code/data/math-train.parquet" data.val_files="$code/data/math-dev.parquet" \
  data.train_batch_size=128 data.gen_batch_size=1 data.max_prompt_length=2048 data.max_response_length=16384 \
  data.filter_overlong_prompts=true data.truncation=error \
  reward.reward_manager.name=dapo reward.custom_reward_function.path="$code/math_integer_reward.py" \
  +reward.reward_kwargs.max_resp_len="${DLRL_DAPO_RESPONSE_LENGTH:-16384}" \
  +reward.reward_kwargs.overlong_buffer_cfg="{enable:true,len:${DLRL_DAPO_OVERLONG_BUFFER:-4096},penalty_factor:1.0,log:true}" \
  actor_rollout_ref.model.path="$model" actor_rollout_ref.model.use_remove_padding=false \
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
  actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=32 actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.loss_agg_mode=token-mean actor_rollout_ref.actor.use_kl_loss=false \
  actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high=0.28 \
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45 \
  actor_rollout_ref.rollout.temperature=0.7 actor_rollout_ref.rollout.top_p=0.95 \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.gdn_prefill_backend=triton \
  trainer.logger='[console]' trainer.project_name=DLRL trainer.experiment_name=qwen35-4b-dapo-v1-smoke \
  trainer.nnodes=1 trainer.n_gpus_per_node=8 trainer.total_training_steps=3 \
  trainer.default_local_dir="$out" trainer.resume_mode=disable trainer.save_freq=-1 \
  trainer.val_before_train=true trainer.test_freq=1 "$@"
