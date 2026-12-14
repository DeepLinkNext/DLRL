#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
framework=$1
task=$2
stage=$3
model=$4
out=$5
nodes=${6:-1}
phase=${7:-smoke}
original=${8:-$model}
resume_budget=${9:-00:05:00:00}
prompts=16
steps=2
verl_save=-1
nemo_checkpoint=(checkpointing.enabled=false)
nemo_response=8192
if [[ "$phase" == smoke && "$framework" == nemo && "$task" == code ]]; then
    nemo_response=4096
fi
if [[ "$phase" == formal ]]; then
    prompts=32
    steps=1000000
    verl_save=10
    nemo_checkpoint=(checkpointing.enabled=true "checkpointing.checkpoint_dir=$out/resume" checkpointing.metric_name=null
        checkpointing.keep_top_k=1 "checkpointing.checkpoint_must_save_by=$resume_budget" grpo.max_num_epochs=1000000)
fi
rank=${NODE_RANK:-0}
master=${MASTER_ADDR:-127.0.0.1}
if (( nodes > 1 )); then
    : "${NODE_RANK:?rjob must set NODE_RANK}" "${MASTER_ADDR:?rjob must set MASTER_ADDR}"
    (( rank >= 0 && rank < nodes ))
fi
case "$framework" in
  verl)
    prefix=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/xtuner-gpu
    export PYTHONPATH="${DLRL_VERL_OVERLAY:-$stage/verl-overlay-ce-v1}:$code"
    if [[ -d "$code/verl-overlay" ]]; then export PYTHONPATH="$code/verl-overlay:$code"; fi
    export CUDA_HOME=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/applications/cuda/cuda-12.8
    export VLLM_ALLREDUCE_USE_SYMM_MEM=0 RAY_DEDUP_LOGS=0
    ray_port=43192
    ;;
  nemo)
    prefix="$stage/frameworks/envs/dlrl-nemo-rl-v080/driver"
    export PYTHONPATH="$stage/nemo-overlay-ce-v1:$code"
    export CUDA_HOME=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/applications/cuda/cuda-13.0
    ray_port=43193
    ;;
  *) exit 2 ;;
esac
export PATH="$prefix/bin:$CUDA_HOME/bin:$PATH" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
export HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export DLRL_TACO_JUDGE="$code/judge"
export RAY_ADDRESS="$master:$ray_port"
unset http_proxy https_proxy all_proxy grpc_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY GRPC_PROXY
export NO_PROXY="localhost,127.0.0.1,$master"
export no_proxy="$NO_PROXY"
done_file="$out/job.exit"
training_done="$out/training.exit"
if (( rank > 0 )); then
    exec > >(tee "$out/worker-rank-$rank.log") 2>&1
    printf 'Waiting for Ray head on rank %s with MASTER_ADDR=%s\n' "$rank" "$master"
    for ((attempt=0; attempt<120; attempt++)); do
        if [[ -s "$done_file" ]]; then exit "$(cat "$done_file")"; fi
        if [[ -s "$out/ray-head.ready" ]]; then break; fi
        sleep 3
    done
    test -s "$out/ray-head.ready"
    read -r RAY_ADDRESS < "$out/ray-head.ready"
    printf 'Joining Ray head %s on rank %s\n' "$RAY_ADDRESS" "$rank"
    node_ip=$(python - "$RAY_ADDRESS" <<'PYCONNECT'
import socket
import sys
host, port = sys.argv[1].rsplit(":", 1)
with socket.create_connection((host, int(port)), timeout=10) as s:
    print(s.getsockname()[0], flush=True)
PYCONNECT
)
    printf 'Ray worker interface %s\n' "$node_ip"
    timeout 360 ray start --node-ip-address="$node_ip" --address="$RAY_ADDRESS" --num-gpus=8 --object-store-memory=34359738368 --disable-usage-stats
    while [[ ! -s "$done_file" && ! -s "$training_done" ]]; do sleep 5; done
    ray stop --force || true
    if [[ -s "$training_done" ]]; then exit "$(cat "$training_done")"; fi
    exit "$(cat "$done_file")"
fi
exec > >(tee "$out/worker.log") 2>&1
trap 'exit 143' TERM
trap 'exit 130' INT
trap 'status=$?; echo "$status" > "$done_file.tmp"; mv -T "$done_file.tmp" "$done_file"' EXIT
if [[ "$task" == code ]]; then
    if [[ "$phase" == formal ]]; then
        touch "$out/judge.requested"
        for ((attempt=0; attempt<120; attempt++)); do
            if [[ -f "$DLRL_TACO_JUDGE/ready" ]]; then break; fi
            sleep 2
        done
    fi
    test -f "$DLRL_TACO_JUDGE/ready"
fi
date -Is > "$out/trainer-launch.txt"
ray start --head --port="$ray_port" --num-gpus=8 --object-store-memory=34359738368 --disable-usage-stats --include-dashboard=false
printf '%s\n' "$RAY_ADDRESS" > "$out/ray-head.ready"
timeout 660 python - "$nodes" <<'PY'
import sys
import time
import ray
ray.init(address="auto")
while sum(n["Alive"] and n["Resources"].get("GPU") == 8 for n in ray.nodes()) != int(sys.argv[1]):
    time.sleep(3)
print(f"DLRL Ray ready: {sys.argv[1]} nodes x 8 GPUs", flush=True)
ray.shutdown()
PY
if [[ "$framework" == verl ]]; then
    DLRL_RECORD_TRAIN_CE=0 python -m verl.trainer.main_ppo \
      algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false \
      "data.train_files=$code/train.parquet" "data.val_files=$code/train.parquet" \
      "data.train_batch_size=$prompts" data.max_prompt_length=2048 data.max_response_length=8192 \
      data.filter_overlong_prompts=true data.trust_remote_code=true data.truncation=error \
      ++data.apply_chat_template_kwargs.return_dict=false \
      "actor_rollout_ref.model.path=$model" actor_rollout_ref.model.trust_remote_code=true \
      actor_rollout_ref.model.use_remove_padding=false \
      +actor_rollout_ref.model.override_config.attn_implementation=sdpa \
      +actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap='[Qwen3_5MoeDecoderLayer,Qwen3_5MoeVisionBlock]' \
      actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.optim.lr=1e-6 \
      "actor_rollout_ref.actor.ppo_mini_batch_size=$prompts" actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
      actor_rollout_ref.actor.use_kl_loss=false \
      actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async \
      actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.temperature=0.7 \
      actor_rollout_ref.rollout.tensor_model_parallel_size=8 \
      actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
      actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
      actor_rollout_ref.rollout.enforce_eager=true \
      +actor_rollout_ref.rollout.engine_kwargs.vllm.kernel_config.enable_flashinfer_autotune=false \
      +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_custom_all_reduce=true \
      +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.gdn_prefill_backend=triton \
      "custom_reward_function.path=$code/verl_reward.py" custom_reward_function.name=compute_score \
      "trainer.nnodes=$nodes" trainer.n_gpus_per_node=8 "trainer.total_training_steps=$steps" trainer.total_epochs=1000000 \
      trainer.logger='[console]' trainer.val_before_train=false trainer.test_freq=-1 "trainer.save_freq=$verl_save" trainer.max_actor_ckpt_to_keep=1 \
      "trainer.default_local_dir=$out/resume" 2>&1 | tee "$out/trainer.log"
else
    export DLRL_NEMO_ONLINE_CONFIG="$stage/nemo-online.yaml"
    export DLRL_NEMO_OVERLAY="${DLRL_NEMO_OVERLAY:-$stage/nemo-overlay-ce-v1}"
    if [[ -d "$code/nemo-overlay" ]]; then export DLRL_NEMO_OVERLAY="$code/nemo-overlay"; fi
    export DLRL_RECORD_TRAIN_CE=0
    bash "$stage/run_nemo_online_v2.sh" "$model" "$out" \
      "cluster.num_nodes=$nodes" cluster.gpus_per_node=8 "grpo.max_num_steps=$steps" "${nemo_checkpoint[@]}" \
      "grpo.num_prompts_per_step=$prompts" grpo.num_generations_per_prompt=8 \
      grpo.val_period=0 grpo.val_at_end=false grpo.val_at_start=false \
      grpo.use_leave_one_out_baseline=false grpo.use_dynamic_sampling=false \
      grpo.batch_multiplier=1 grpo.reward_shaping.enabled=false grpo.reward_scaling.enabled=false \
      loss_fn.use_importance_sampling_correction=false loss_fn.truncated_importance_sampling_type=null \
      loss_fn.truncated_importance_sampling_ratio=null loss_fn.ratio_clip_max=0.2 \
      "policy.train_global_batch_size=$((prompts * 8))" "policy.max_total_sequence_length=$((2048 + nemo_response))" \
      '+policy.automodel_cfg.automodel_kwargs.backend={_target_:nemo_automodel.components.models.common.utils.BackendConfig,dispatcher:torch,experts:torch_mm}' \
      policy.optimizer.kwargs.lr=1e-6 policy.optimizer.kwargs.master_weights=false \
      policy.optimizer.kwargs.store_param_remainders=false \
      policy.optimizer.kwargs.exp_avg_dtype=torch.float32 policy.optimizer.kwargs.exp_avg_sq_dtype=torch.float32 \
      policy.automodel_cfg.activation_checkpointing=true "policy.generation.max_new_tokens=$nemo_response" policy.generation.temperature=0.7 \
      policy.generation.vllm_cfg.tensor_parallel_size=2 \
      +policy.generation.vllm_kwargs.language_model_only=true \
      data.train.dataset_name=ResponseDataset "+data.train.data_path=$code/train.jsonl" \
      data.train.split_validation_size=0 data.validation.dataset_name=ResponseDataset \
      "+data.validation.data_path=$code/validation.jsonl" env.math.math_verify_impl=hf_math_verify
fi

if [[ "$phase" == formal ]]; then
    date -Is > "$out/trainer-ended.txt"
    printf '0\n' > "$training_done.tmp"
    mv -T -- "$training_done.tmp" "$training_done"
    ray stop --force
    if [[ "$framework" == verl ]]; then
        step=$(<"$out/resume/latest_checkpointed_iteration.txt")
        python -m verl.model_merger merge --backend fsdp \
            --trust-remote-code --local_dir "$out/resume/global_step_$step/actor" --target_dir "$out/final" 2>&1 | tee "$out/export.log"
    else
        checkpoint=$(find "$out/resume" -maxdepth 1 -type d -name 'step_*' | sort -V | tail -1)
        test -n "$checkpoint"
        shards="$checkpoint/policy/weights"
        if [[ -d "$shards/model/.hf_metadata" ]]; then shards="$shards/model"; fi
        bash "$code/consolidate_nemo_policy.sh" "$stage" "$model" "$shards" "$out"
        mv "$shards/consolidated" "$out/final"
    fi
    test -s "$out/final/model.safetensors.index.json" || test -s "$out/final/model.safetensors"
    install -m 644 "$model/config.json" "$out/final/config.json"
    slime_prefix="$stage/frameworks/envs/dlrl-slime-v032-cu129"
    vendor="$slime_prefix/lib/python3.12/site-packages/nvidia"
    export PATH="$slime_prefix/bin:$PATH" CUDA_HOME="$slime_prefix"
    export LD_LIBRARY_PATH="$slime_prefix/lib:$slime_prefix/targets/x86_64-linux/lib:$vendor/cudnn/lib:$vendor/nccl/lib:$vendor/nvshmem/lib:$stage/slime-cuda-lib:$vendor/cuda_runtime/lib"
    export CPATH="$vendor/curand/include:$vendor/cublas/include${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$stage/slime-cuda-lib:$vendor/cuda_runtime/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export PYTHONPATH="$stage/frameworks/slime-numpy23-overlay:$code"
    bash "$code/run-evaluation.sh" "$original" "$out" 2>&1 | tee "$out/eval.log"
    rm -r -- "$out/resume"
    date -Is > "$out/experiment.complete"
fi
