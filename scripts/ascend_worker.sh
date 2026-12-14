#!/usr/bin/env bash
set -Eeo pipefail
trap 'printf "DLRL Ascend worker failed at line %s: %s\n" "$LINENO" "$BASH_COMMAND" >&2' ERR

run=$1
environment=$2
chip=$3
model=$4
algorithm=$5
devices=$6
checkpoint=$7
data=$8
pairs=$9
visible=${10}
shift 10
root="$run/source"
out="$run/training"
family=$model
case "$model" in
    qwen35-4b) family=qwen ;;
    intern-s1-mini|intern-s2-preview) family=intern ;;
    gemma4-e2b-it) family=gemma ;;
    glm47-flash) family=glm ;;
    gpt-oss-20b) family=gpt-oss ;;
esac

set_state() {
    printf '%s\n' "$1" > "$run/.state.tmp"
    mv -- "$run/.state.tmp" "$run/state"
}
exec > "$run/worker.log" 2>&1
telemetry_pid=
lock_root=${DLRL_ASCEND_LOCK_ROOT:-$(dirname "$run")}
on_exit() {
    local status=$?
    if [[ -n "$telemetry_pid" ]]; then
        kill "$telemetry_pid" 2>/dev/null || true
        wait "$telemetry_pid" 2>/dev/null || true
    fi
    if (( status )); then set_state Failed; fi
}
trap on_exit EXIT
trap 'exit 143' TERM
if [[ "$chip" == 910C && "$algorithm" != dpo ]]; then
    # Keep the shared runtime serialized unless this job has its own queue ports and Ray instance.
    queue_port=${DLRL_ASCEND_QUEUE_PORT:-}
    exec {online_fd}>"$lock_root/.910c-online${queue_port:+-${queue_port}}.lock"
    flock "$online_fd"
fi
source "$environment"
set -euo pipefail
if [[ -n "$visible" ]]; then export ASCEND_RT_VISIBLE_DEVICES="${DLRL_ASCEND_RUNTIME_VISIBLE:-$visible}"; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
DLRL_PYTHON=$(command -v "${DLRL_PYTHON:-python3}")
export DLRL_PYTHON
if [[ -n "${DLRL_ASCEND_SCENARIO:-}" ]]; then
    (cd "$data" && sha256sum --check inputs.sha256)
    cp -- "$data/inputs.sha256" "$run/inputs.sha256"
else
    sha256sum "$data"/{train,dev,test}.parquet > "$run/inputs.sha256"
fi
if [[ "$algorithm" == dpo ]]; then sha256sum "$pairs" >> "$run/inputs.sha256"; fi
(
    cd "$root"
    find . -type f -print0 | sort -z | xargs -0 sha256sum
) > "$run/source.sha256"
npu-smi info > "$run/npu-start.txt"
if [[ "$chip" == 910C && -n "$visible" ]]; then
    # A3 reports process ownership by board, with two physical device IDs per board.
    boards=$(awk -F'|' -v ids="$visible" '
        BEGIN { n=split(ids, selected, ","); for (i=1; i<=n; i++) want[selected[i]]=1 }
        $3 ~ /^ *OK / { split($2, fields, " "); board=fields[1] }
        $3 ~ /:[[:xdigit:]]+:[[:xdigit:]]+[.]/ {
            split($2, fields, " "); if (fields[2] in want) { print board; found++ }
        }
        END { if (n!=found) exit 1 }
    ' "$run/npu-start.txt" | sort -nu)
    locks=()
    share_board=${DLRL_ASCEND_USE_IDLE_SIBLING:-0}
    if [[ "$share_board" == 1 ]]; then
        [[ "$devices" == 1 ]] || { echo "A shared board requires exactly one visible NPU"; exit 1; }
    else
        for board in $boards; do
            exec {lock_fd}>"$lock_root/.910c-board-${board}.lock"
            locks+=("$lock_fd")
            flock "$lock_fd"
        done
    fi
    for physical in $(tr ',' '\n' <<< "$visible" | sort -n); do
        exec {lock_fd}>"$lock_root/.910c-device-${physical}.lock"
        locks+=("$lock_fd")
        flock "$lock_fd"
    done
    npu-smi info > "$run/npu-start.txt"
    if [[ "$share_board" == 1 ]]; then
        awk -F'|' -v visible="$visible" '
            $3 ~ /^ *OK / { split($2, fields, " "); board=fields[1] }
            $3 ~ /:[[:xdigit:]]+:[[:xdigit:]]+[.]/ {
                split($2, fields, " ")
                if (fields[2] == visible) { owner_board=board; owner_chip=fields[1]; found=1 }
            }
            $2 ~ /^ *[0-9]+ +[0-9]+ +$/ && $3 ~ /^ *[0-9]+ *$/ {
                split($2, fields, " ")
                if (found && fields[1] == owner_board && fields[2] == owner_chip) busy=1
            }
            END { if (!found || busy) exit 1 }
        ' "$run/npu-start.txt" || { echo "Physical NPU $visible unavailable"; exit 1; }
    else
        for board in $boards; do
            grep -Eq "No running processes found in NPU $board[[:space:]]*[|]" "$run/npu-start.txt" ||
                { echo "910C board $board already has NPU processes"; exit 1; }
        done
    fi
    (
        for fd in "${locks[@]}"; do exec {fd}>&-; done
        if [[ -n "${online_fd:-}" ]]; then exec {online_fd}>&-; fi
        printf 'timestamp,physical_device,aicore_pct,hbm_mib,hbm_capacity_mib\n'
        while true; do
            now=$(date -Iseconds)
            npu-smi info | awk -F'|' -v ids="$visible" -v timestamp="$now" '
                BEGIN { n=split(ids, selected, ","); for (i=1; i<=n; i++) want[selected[i]]=1 }
                $3 ~ /:[[:xdigit:]]+:[[:xdigit:]]+[.]/ {
                    split($2, device, " "); if (!(device[2] in want)) next
                    split($4, usage, /[[:space:]\/]+/)
                    printf "%s,%s,%s,%s,%s\n", timestamp, device[2], usage[2], usage[5], usage[6]
                }
            '
            sleep 15
        done
    ) > "$run/npu.csv" 2>&1 &
    telemetry_pid=$!
fi
set_state Running
date -Iseconds > "$run/started-at.txt"
if [[ -n "${DLRL_ASCEND_SCENARIO:-}" ]]; then
    bash "$root/scripts/ascend_scenario.sh" "$run" "$checkpoint" "$data" "$devices" "$@"
    test -s "$run/comparison.json"
    date -Iseconds > "$run/experiment.complete"
    set_state Succeeded
    exit 0
fi
if [[ -n "${DLRL_ASCEND_BENCHMARK_STEPS:-}" ]]; then
    date -Iseconds > "$run/training-started.txt"
    "$DLRL_PYTHON" "$root/ascend/launch.py" train \
        --benchmark --benchmark-no-save --chip "$chip" --model "$model" --algorithm "$algorithm" \
        --devices "$devices" --steps "$DLRL_ASCEND_BENCHMARK_STEPS" --checkpoint "$checkpoint" \
        --out "$out" --data "$data" "$@" 2>&1 | tee "$run/trainer.log"
    test -f "$out/benchmark.done"
    date -Iseconds > "$run/training-ended.txt"
    set_state Succeeded
    exit 0
fi
"$DLRL_PYTHON" "$root/scripts/verify_ascend.py" "$chip" "$model" "$algorithm" "$devices" "$checkpoint" "$data" "$pairs"

args=(--capture-training --chip "$chip" --model "$model" --algorithm "$algorithm"
    --devices "$devices" --steps 2 --checkpoint "$checkpoint" --out "$out")
if [[ "$algorithm" == dpo ]]; then
    args+=(--pairs "$pairs" --batch 4 --response-tokens 2048)
else
    args+=(--data "$data" "$@")
fi
date -Iseconds > "$run/training-started.txt"
"$DLRL_PYTHON" "$root/ascend/launch.py" train "${args[@]}" 2>&1 | tee "$run/trainer.log"
date -Iseconds > "$run/training-ended.txt"
if [[ -n "${online_fd:-}" ]]; then flock -u "$online_fd"; fi
test -f "$out/training.done"
for step in 1 2; do
    test -s "$out/training-ce/step-$step.json"
    test -s "$out/training-loss/step-$step.json"
    test -s "$out/training-logits/step-$step.pt"
done
tp=1
case "$model" in gpt-oss-20b|intern-s2-preview|glm47-flash) tp=2 ;; esac
if [[ "$chip" == 910B2 && "$model" == gpt-oss-20b ]]; then tp=4; fi
(( tp <= devices )) || { echo "Evaluation TP $tp exceeds the $devices allocated devices" >&2; exit 1; }
if [[ "$chip" == 910C ]]; then
    eval_lock_root=${DLRL_ASCEND_LOCK_ROOT:-/tmp/dlrl-910c-eval-${UID}}
    (umask 077; mkdir -p -- "$eval_lock_root")
    exec {eval_fd}>"$eval_lock_root/.910c-eval.lock"
    flock "$eval_fd"
fi
date -Iseconds > "$run/eval-started.txt"
eval_weights="$out/final"
if [[ "$family" == gemma && -n "${DLRL_ASCEND_GEMMA_EVAL_RESTORE:-}" ]]; then
    eval_weights="$out/final-eval-view"
    mkdir -p -- "$eval_weights"
    if [[ ! -s "$eval_weights/config.json" ]]; then
        cp -al -- "$out/final/." "$eval_weights/"
    fi
    "$DLRL_PYTHON" "$DLRL_ASCEND_GEMMA_EVAL_RESTORE" "$checkpoint" "$eval_weights"
fi
DLRL_SUBSET_DATA="$data" bash "$root/run_gsm8k_subset_pair.sh" \
    "$checkpoint" "$eval_weights" "$out/gsm8k-subset-v1" "$family" ascend "$tp"
test -s "$out/gsm8k-subset-v1/comparison.json"
date -Iseconds > "$run/eval-ended.txt"
if [[ -d "$out/resume" ]]; then rm -r -- "$out/resume"; fi
date -Iseconds > "$run/experiment.complete"
set_state Succeeded
