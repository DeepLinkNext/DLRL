#!/usr/bin/env bash
set -euo pipefail
code_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=${1:?pass the starting checkpoint}
run=${2:?pass a new benchmark output path}
mode=${3:-train}
micro_batch=${4:-1}
[[ "$mode" == train || "$mode" == config ]]
[[ "$micro_batch" == 1 || "$micro_batch" == 2 || "$micro_batch" == 4 ]]
env_prefix=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/xtuner-gpu
verl_upstream=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/sunzhichao/code/Vision-OPD
verl_commit=c2e345fcab10c806ba83e2ec6e1e246d73e7aba2
conv_path="$code_dir/perf-deps/causal-conv1d-1.7.0-cu12-torch2.10"
export CUDA_HOME=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/applications/cuda/cuda-12.8
export PATH="$env_prefix/bin:$CUDA_HOME/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
python="$env_prefix/bin/python"
test -x "$CUDA_HOME/bin/nvcc"
test -s "$model/config.json"
test -s "$code_dir/data/math-train.parquet"
test -s "$code_dir/data/math-dev.parquet"
test -d "$conv_path"
mkdir -p "$run"
exec 9>"$run/run.lock"
flock -n 9
if [[ "$mode" == train ]]; then test ! -e "$run/trainer.log"; fi

# Patch only this job's snapshot. The Triton function returns flat per-token outputs;
# the padded actor and log-prob worker both index these as [batch, sequence].
snapshot=$(mktemp -d "$run/verl.XXXXXXXX")
git -C "$verl_upstream" archive "$verl_commit" verl | tar -xf - -C "$snapshot"
python3 - "$snapshot/verl" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
path = root / "models/transformers/qwen3_5.py"
source = path.read_text()
start = source.index("def forward_with_triton_backend(")
target = source[start:]
for name in ("log_probs", "entropy"):
    before = f"        {name}={name},"
    assert target.count(before) == 1, before
    target = target.replace(before, f"        {name}={name}.view_as(rolled_labels),")
path.write_text(source[:start] + target)

# This checkout saves the last step even when save_freq is disabled.
path = root / "trainer/ppo/ray_trainer.py"
source = path.read_text()
before = "if is_last_step or (self.config.trainer.save_freq > 0 and ("
after = "if self.config.trainer.save_freq > 0 and (is_last_step or ("
assert source.count(before) == 1
path.write_text(source.replace(before, after))
PY
export PYTHONPATH="$snapshot:$conv_path${PYTHONPATH:+:$PYTHONPATH}"

args=(
  algorithm.adv_estimator=grpo algorithm.use_kl_in_reward=false
  data.train_files="$code_dir/data/math-train.parquet"
  data.val_files="$code_dir/data/math-dev.parquet"
  data.train_batch_size=128 data.max_prompt_length=2048 data.max_response_length=16384
  data.filter_overlong_prompts=true data.truncation=error
  actor_rollout_ref.model.path="$model" actor_rollout_ref.model.use_remove_padding=false
  +actor_rollout_ref.model.override_config.attn_implementation=sdpa
  actor_rollout_ref.model.use_fused_kernels=true
  actor_rollout_ref.model.fused_kernel_options.impl_backend=triton
  actor_rollout_ref.actor.strategy=fsdp2 actor_rollout_ref.actor.optim.lr=3e-6
  actor_rollout_ref.actor.ppo_mini_batch_size=8
  +actor_rollout_ref.actor.fsdp_config.wrap_policy.transformer_layer_cls_to_wrap='[Qwen3_5DecoderLayer,Qwen3_5VisionBlock]'
  actor_rollout_ref.actor.clip_ratio_low=0.2 actor_rollout_ref.actor.clip_ratio_high=0.28
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$micro_batch"
  actor_rollout_ref.actor.use_kl_loss=false
  # The fork forwards this flag to the actor even under vanilla GRPO.
  actor_rollout_ref.actor.self_distillation.full_logit_distillation=false
  actor_rollout_ref.rollout.name=vllm actor_rollout_ref.rollout.mode=async
  +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.gdn_prefill_backend=triton
  actor_rollout_ref.rollout.n=8 actor_rollout_ref.rollout.tensor_model_parallel_size=1
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$micro_batch"
  actor_rollout_ref.rollout.gpu_memory_utilization=0.45
  actor_rollout_ref.rollout.temperature=0.7 actor_rollout_ref.rollout.top_p=0.95
  custom_reward_function.path="$code_dir/math_integer_reward.py" custom_reward_function.name=compute_score
  trainer.logger='[console]' trainer.project_name=DLRL trainer.experiment_name=qwen35-4b-math-grpo-perf
  trainer.nnodes=1 trainer.n_gpus_per_node=8 trainer.total_training_steps=3
  trainer.default_local_dir="$run" trainer.resume_mode=disable trainer.save_freq=-1
  trainer.val_before_train=false trainer.test_freq=-1
)
if [[ "$mode" == config ]]; then
  exec "$python" -m verl.trainer.main_ppo --cfg job "${args[@]}"
fi

"$python" "$code_dir/check_math_grpo_perf.py" "$model" | tee "$run/kernel-check.log"
"$python" -m verl.trainer.main_ppo "${args[@]}" 2>&1 | tee "$run/trainer.log"

"$python" - "$run" <<'PY'
import json
import re
import sys
from pathlib import Path

run = Path(sys.argv[1])
metrics = ("timing_s/step", "timing_s/gen", "timing_s/old_log_prob", "timing_s/update_actor",
           "response_length/mean", "response_length/clip_ratio", "actor/grad_norm",
           "perf/mfu/actor", "perf/max_memory_allocated_gb", "perf/max_memory_reserved_gb")
steps = {}
with (run / "trainer.log").open() as stream:
    for line in stream:
        match = re.search(r"\bstep:(\d+) - global_seqlen/", line)
        if match:
            step = int(match[1])
            row = {"step": step}
            for key in metrics:
                value = re.search(r" - " + re.escape(key) + r":(?:np\.float64\()?([-\d.eE+]+)", line)
                if value:
                    row[key] = float(value[1])
            steps[step] = row
assert sorted(steps) == [1, 2, 3], steps
timed = [steps[index] for index in (2, 3)]
total = sum(step["timing_s/step"] for step in timed)
generated = sum(step["response_length/mean"] * 1024 for step in timed)
summary = {
    "steps": list(steps.values()),
    "timed_steps": [2, 3],
    "mean_step_seconds": total / len(timed),
    "generation_tokens_per_second_per_gpu_end_to_end": generated / total / 8,
}
tmp = run / "benchmark.summary.json.tmp"
tmp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
tmp.replace(run / "benchmark.summary.json")
print(json.dumps(summary, allow_nan=False))
PY
