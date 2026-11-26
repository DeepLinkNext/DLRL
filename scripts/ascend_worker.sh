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
trap 'status=$?; if (( status )); then set_state Failed; fi' EXIT
trap 'exit 143' TERM
set_state Running
date -Iseconds > "$run/started-at.txt"
source "$environment"
set -euo pipefail
if [[ -n "$visible" ]]; then export ASCEND_RT_VISIBLE_DEVICES="$visible"; fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
DLRL_PYTHON=$(command -v "${DLRL_PYTHON:-python3}")
export DLRL_PYTHON
"$DLRL_PYTHON" "$root/scripts/verify_ascend.py" "$chip" "$model" "$algorithm" "$devices" "$checkpoint" "$data" "$pairs"

args=(--capture-training --chip "$chip" --model "$model" --algorithm "$algorithm"
    --devices "$devices" --steps 2 --checkpoint "$checkpoint" --out "$out")
if [[ "$algorithm" == dpo ]]; then
    args+=(--pairs "$pairs" --batch 4 --response-tokens 2048)
else
    args+=(--data "$data" "$@")
fi
"$DLRL_PYTHON" "$root/ascend/launch.py" train "${args[@]}" 2>&1 | tee "$run/trainer.log"
test -f "$out/training.done"
for step in 1 2; do
    test -s "$out/training-ce/step-$step.json"
    test -s "$out/training-loss/step-$step.json"
    test -s "$out/training-logits/step-$step.pt"
done
tp=1
case "$model" in gpt-oss-20b|intern-s2-preview|glm47-flash) tp=2 ;; esac
if [[ "$chip" == 910B2 && "$model" == gpt-oss-20b ]]; then tp=4; fi
DLRL_SUBSET_DATA="$data" bash "$root/run_gsm8k_subset_pair.sh" \
    "$checkpoint" "$out/final" "$out/gsm8k-subset-v1" "$family" ascend "$tp"
test -s "$out/gsm8k-subset-v1/comparison.json"
if [[ -d "$out/resume" ]]; then rm -r -- "$out/resume"; fi
date -Iseconds > "$run/experiment.complete"
set_state Succeeded
