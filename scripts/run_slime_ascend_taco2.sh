#!/usr/bin/env bash
set -Eeuo pipefail
run=$1
work=$2
data=$3
bubblewrap=$4
role=${DLRL_TACO_ROLE:-head}
devices=${DLRL_TACO_DEVICES:-16}
[[ "$devices" =~ ^[0-9]+$ ]]
(( devices >= 16 && devices % 16 == 0 ))
rollout_devices=$((devices - 8))
updates=${DLRL_TACO_UPDATES:-2}
prompt_offset=${DLRL_TACO_PROMPT_OFFSET:-0}
code="$run/source"
slime="$work/slime-ascend/slime"
original="$run/verl-step4-hf"
model="$work/projected"
reference="$work/reference"
checkpoint="$work/checkpoint"
save_interval=1
extra_train_args=()
if [[ -n "${DLRL_TACO_BUDGET_PLAN:-}" ]]; then
    model="$run/initial-hf"
    reference="$run/reference"
    checkpoint="$run/megatron"
    save_interval="$updates"
    extra_train_args+=(--rollout-max-prompt-len 2048)
fi
if (( devices > 16 )); then
    extra_train_args+=(
        --num-gpus-per-node 16
        --update-weight-transport disk --update-weight-disk-dir "$run/weight-sync"
        --update-weight-local-checkpoint-dir "$work/rollout-weights"
    )
    export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH="$run/.ray-token"
fi
if [[ -n "${DLRL_TACO_MIXED_REWARD_CANDIDATES:-}" ]]; then
    extra_train_args+=(
        --dynamic-sampling-filter-path slime.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std
        --over-sampling-batch-size "$DLRL_TACO_MIXED_REWARD_CANDIDATES"
    )
fi
snapshots="$run/attempts/$(hostname)/snapshots"
replay="$run/replay-first"
cd "$slime"
export PYTHONUNBUFFERED=1 SLIME_ACCELERATOR=npu
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$slime:$code:${PYTHONPATH:-}"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export RAY_EXPERIMENTAL_NOSET_CUDA_VISIBLE_DEVICES=1 RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
export CUDA_DEVICE_MAX_CONNECTIONS=1 SLIME_ENABLE_PROFILING=False
export RAY_TMPDIR="$work/ray"
if (( devices > 16 )) || [[ -n "${DLRL_TACO_BUDGET_PLAN:-}" ]]; then
    RAY_TMPDIR=$(mktemp -d /tmp/dlrl-ray.XXXXXX)
fi
export HCCL_CONNECT_TIMEOUT=1800 HCCL_EXEC_TIMEOUT=1800
export HCCL_DETERMINISTIC=True HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-512}" LCCL_DETERMINISTIC=1
export CLOSE_MATMUL_K_SHIFT=1 ATB_LLM_LCOC_ENABLE=0 ASCEND_COREDUMP_SIGNAL=none
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60050}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}"
export no_proxy="127.0.0.1,localhost,$(hostname -i | awk '{print $1}')${no_proxy:+,$no_proxy}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export DLRL_TACO_JUDGE="$work/judge"
if [[ -n "${DLRL_TACO_BUDGET_PLAN:-}" ]]; then
    export DLRL_TACO_JUDGE="$run/judge"
fi
export DLRL_TACO_ROLLOUT_DIR="$(dirname "$snapshots")"
if [[ -d "$replay" ]]; then
    (cd "$replay"; sha256sum --check inputs.sha256) > "$run/replay-check.log"
    export DLRL_TACO_FIRST_ROLLOUT="$replay/rollout-0.pt"
fi
judge_pid=
ray_started=0

cleanup() {
    local status=$?
    if (( ray_started )); then ray stop >> "$run/ray.log" 2>&1 || true; fi
    if [[ -n "$judge_pid" ]]; then
        touch "$work/judge.done"
        wait "$judge_pid" || true
    fi
    if (( status )) && [[ "$role" == head ]]; then printf '%s\n' Failed > "$run/state"; fi
}
trap cleanup EXIT
trap 'exit 143' TERM

if [[ "$role" == worker* ]]; then
    for ((attempt=0; attempt<240; attempt++)); do
        if [[ -s "$run/ray-address" ]]; then break; fi
        if [[ $(cat "$run/state") == Failed ]]; then exit 1; fi
        sleep 5
    done
    address=$(cat "$run/ray-address")
    export no_proxy="${address%:*},$no_proxy"
    ray start --address "$address" --num-cpus 64 --resources='{"NPU":16}' --disable-usage-stats
    ray_started=1
    while true; do
        case $(cat "$run/state") in
            VerifyingUpdates|Evaluating|Succeeded) exit 0 ;;
            Failed) exit 1 ;;
        esac
        sleep 10
    done
fi

printf '%s\n' VerifyingInputs > "$run/state"
(cd "$data"; sha256sum --check inputs.sha256) > "$run/input-check.log"
asset_root="$original"
manifest="$run/verl-step4-hf.manifest.json"
if [[ -n "${DLRL_TACO_BUDGET_PLAN:-}" ]]; then
    asset_root="$model"
    manifest="$run/initial-hf.manifest.json"
    python - "$DLRL_TACO_BUDGET_PLAN" "$updates" <<'PY'
import sys
from taco_actor_budget import check_plan
check_plan(sys.argv[1], int(sys.argv[2]), 32, 8, 2048, 8192)
PY
fi
python - "$asset_root" "$manifest" "$data" "$work" "$prompt_offset" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

original,manifest_path,data,work=map(Path,sys.argv[1:5])
offset=int(sys.argv[5])
manifest=json.loads(manifest_path.read_text())
for name,expected in manifest.items():
    path=original/name
    with path.open("rb") as handle:
        if path.stat().st_size!=expected["bytes"] or file_digest(handle,"sha256").hexdigest()!=expected["sha256"]:
            raise ValueError(f"Starting checkpoint differs: {name}")
with (work/"train.jsonl").open("w") as output:
    rows=pq.read_table(data/"train.parquet").to_pylist()
    assert len(rows)==1024
    for row in rows[offset:]:
        assert row["data_source"]=="taco"
        record={"prompt":row["prompt"],"label":row["reward_model"]["ground_truth"]}
        output.write(json.dumps(record,ensure_ascii=False)+"\n")
PY
python "$code/taco_judge.py" serve --code "$data" --done "$work/judge.done" \
    --exchange "$DLRL_TACO_JUDGE" --until-done --workers 12 --bubblewrap "$bubblewrap" \
    > "$run/taco-judge.log" 2>&1 &
judge_pid=$!
for ((attempt=0; attempt<120; attempt++)); do
    if [[ -f "$DLRL_TACO_JUDGE/ready" ]]; then break; fi
    kill -0 "$judge_pid"
    sleep 1
done
test -f "$DLRL_TACO_JUDGE/ready"

printf '%s\n' ConvertingWeights > "$run/state"
if [[ ! -d "$model" ]]; then
    python "$code/prepare_intern_s2_text_checkpoint.py" "$original" "$model"
fi
source scripts/models/qwen3.5-35B-A3B.sh
MODEL_ARGS+=(--vocab-size 251392)
if [[ -n "${DLRL_TACO_BUDGET_PLAN:-}" ]]; then
    git apply "$code/slime_qwen35_reload_experts.patch"
fi
if (( devices > 16 )); then
    git apply "$code/slime_assign_rollout_ports.patch"
fi
if [[ -f "$code/slime_rollout_startup_timeout.patch" ]]; then
    git apply "$code/slime_rollout_startup_timeout.patch"
fi
if [[ -s "$reference/release/.metadata" && $(cat "$reference/latest_checkpointed_iteration.txt") == release ]]; then
    printf '%s\n' "Reusing converted checkpoint $reference" > "$run/convert-reused.log"
else
    torchrun --standalone --nproc-per-node 8 tools/convert_hf_to_torch_dist.py \
        "${MODEL_ARGS[@]}" --hf-checkpoint "$model" --save "$reference" \
        > "$run/convert.log" 2>&1
fi
test -s "$reference/latest_checkpointed_iteration.txt"

mkdir -p "$(dirname "$snapshots")"
sglang_config="$(dirname "$snapshots")/sglang.yaml"
cat > "$sglang_config" <<YAML
sglang:
  - name: actor
    server_groups:
      - worker_type: regular
        num_gpus: $rollout_devices
        num_gpus_per_engine: 2
        overrides:
          enable_multimodal: false
YAML

printf '%s\n' Training > "$run/state"
head_ip=$(hostname -i | awk '{print $1}')
ray start --head --node-ip-address "$head_ip" --port 6379 --num-cpus 64 \
    --include-dashboard=false --resources='{"NPU":16}' \
    --disable-usage-stats > "$run/ray.log" 2>&1
ray_started=1
if (( devices > 16 )); then
    printf '%s:6379\n' "$head_ip" > "$run/ray-address.tmp"
    mv "$run/ray-address.tmp" "$run/ray-address"
fi
python - "$devices" <<'PY'
import sys
from time import monotonic, sleep
import ray
ray.init(address="auto")
expected=int(sys.argv[1])
deadline=monotonic()+1200
while ray.cluster_resources().get("NPU", 0) < expected and monotonic() < deadline:
    sleep(5)
resources=ray.cluster_resources()
print(resources)
assert resources.get("NPU")==expected
PY
launch=(
    python train.py
    --actor-num-nodes 1 --actor-num-gpus-per-node 8 --rollout-num-gpus "$rollout_devices"
    --rollout-num-gpus-per-engine 2
    "${MODEL_ARGS[@]}" --hf-checkpoint "$model" --ref-load "$reference" --model-name qwen3_5_moe
    --prompt-data "$work/train.jsonl" --input-key prompt --label-key label --apply-chat-template
    --custom-rm-path taco_reward.reward --num-rollout "$updates"
    --rollout-function-path taco_replay_first_rollout.generate_rollout
    --rollout-batch-size 32 --n-samples-per-prompt 8 --global-batch-size 256
    --rollout-max-response-len 8192 --rollout-temperature 0.7 --rollout-top-p 1
    --advantage-estimator grpo --kl-coef 0.0 --entropy-coef 0.0 --eps-clip 0.2 --eps-clip-high 0.2
    --tensor-model-parallel-size 2 --sequence-parallel --pipeline-model-parallel-size 1
    --context-parallel-size 1 --expert-model-parallel-size 8 --expert-tensor-parallel-size 1
    --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
    --use-dynamic-batch-size --max-tokens-per-gpu 10240 --log-probs-chunk-size 256
    --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1
    --adam-beta1 0.9 --adam-beta2 0.98 --optimizer-cpu-offload
    --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer
    --attention-dropout 0.0 --hidden-dropout 0.0 --accumulate-allreduce-grads-in-fp32
    --attention-softmax-in-fp32 --attention-backend flash
    --sglang-config "$sglang_config"
    --sglang-device npu --sglang-attention-backend ascend --sglang-mem-fraction-static 0.65
    --sglang-max-running-requests 32 --sglang-disable-cuda-graph --sglang-mamba-ssm-dtype bfloat16
    --save "$checkpoint" --save-interval "$save_interval" --no-save-optim --save-hf "$snapshots/{rollout_id}"
    "${extra_train_args[@]}"
)
printf '%q ' "${launch[@]}" > "$run/training-command.txt"
printf '\n' >> "$run/training-command.txt"
RAY_ADDRESS=auto "${launch[@]}" 2>&1 | tee "$run/trainer.log"
ray stop >> "$run/ray.log" 2>&1
ray_started=0

printf '%s\n' VerifyingUpdates > "$run/state"
judge_evidence="$run/training-judge-evidence.log"
if [[ -d "$replay" ]]; then
    cat "$replay/taco-judge.log" "$run/taco-judge.log" > "$judge_evidence"
else
    cp "$run/taco-judge.log" "$judge_evidence"
fi
if [[ -n "${DLRL_TACO_BUDGET_PLAN:-}" ]]; then
    python "$code/verify_taco_budget_stage.py" verify "$run" "$model" "$snapshots/$((updates - 1))"
else
    python "$code/verify_slime_taco_updates.py" "$run/trainer.log" "$judge_evidence" \
        "$model" "$snapshots/0" "$snapshots/1" "$run/updates.json"
fi
printf '%s\n' Evaluating > "$run/state"
if [[ -n "${DLRL_TACO_BUDGET_PLAN:-}" ]]; then
    pids=()
    mkdir -p "$run/evaluation-shards"
    IFS=, read -ra visible <<< "${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
    test "${#visible[@]}" -eq 16
    for ((shard=0; shard<4; shard++)); do
        offset=$((shard * 4))
        eval_devices=$(IFS=,; printf '%s' "${visible[*]:offset:4}")
        ASCEND_RT_VISIBLE_DEVICES="$eval_devices" python "$code/eval_taco_greedy.py" \
            "$snapshots/$((updates - 1))" "$original" "$data/test-100.jsonl" \
            "$run/evaluation-shards/$shard" --device npu --backend sglang --tp 4 \
            --shards 4 --shard-index "$shard" > "$run/evaluation-shards/$shard.log" 2>&1 &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    (( ! failed ))
    python "$code/verify_taco_budget_stage.py" combine "$run" "$data/test-100.jsonl" 4 18
else
    python "$code/eval_taco_greedy.py" "$snapshots/$((updates - 1))" "$original" "$data/test-100.jsonl" \
        "$run/trained" --device npu --backend sglang --tp 4 2>&1 | tee "$run/eval.log"
fi
printf '%s\n' Succeeded > "$run/state"
