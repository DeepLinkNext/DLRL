#!/usr/bin/env bash
set -euo pipefail
out=${1:?pass the failed GLM run directory}
stage=${2:?pass the Hopper staging directory}
[[ $(cat "$out/worker-exit-code.txt") != 0 ]]
[[ $(cat "$out/resume/latest_checkpointed_iteration.txt") == 2 ]]
test -s "$out/training-ended.txt"
test -s "$out/final/config.json"
test -s "$out/gsm8k-subset-v1/initial/summary.json"
for step in 1 2; do
    test -s "$out/training-ce/step-$step.json"
    test -s "$out/training-logits/step-$step.pt"
done
exec 9>"$out/eval-retry.lock"
flock -n 9
[[ ! -e "$out/experiment.complete" ]]
exec > >(tee -a "$out/eval-retry-glm.log") 2>&1
date -Iseconds > "$out/eval-retry-started.txt"
trap 'printf "%s\n" "$?" > "$out/eval-retry-exit-code.txt"' EXIT
export DLRL_SUBSET_DATA="$stage/data/gsm8k-dlrl-short16-v1"
sha256sum --check --quiet "$out/inputs.sha256"
checkpoint=$(sed -n 's/^checkpoint=//p' "$out/recipe.txt")
bash "$out/eval/run_gsm8k_subset_pair.sh" "$checkpoint" "$out/final" \
    "$out/gsm8k-subset-v1" glm vllm 2
test -s "$out/gsm8k-subset-v1/comparison.json"
rm -r -- "$out/resume"
date -Iseconds > "$out/experiment.complete"
