#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=${DLRL_SCNET_ROOT:-$HOME/dlrl-bw1000}
mode=${1:---dry-run}
case "$mode" in --dry-run|--submit) ;; *) echo "Usage: $0 [--dry-run|--submit]" >&2; exit 2 ;; esac
: "${DLRL_SCNET_STEPS:?set the agreed number of optimizer updates}"
: "${DLRL_SCNET_BATCH:?set the agreed global batch (must be divisible by 8)}"
: "${DLRL_SCNET_ROLLOUTS:?set completions per prompt}"
: "${DLRL_SCNET_RESPONSE_TOKENS:?set response token limit}"
: "${DLRL_SCNET_WALLTIME:?set per-job Slurm time limit}"
for name in DLRL_SCNET_STEPS DLRL_SCNET_BATCH DLRL_SCNET_ROLLOUTS DLRL_SCNET_RESPONSE_TOKENS; do
    if [[ ! ${!name} =~ ^[1-9][0-9]*$ ]]; then
        echo "$name must be a positive integer" >&2
        exit 2
    fi
done
if (( DLRL_SCNET_BATCH % 8 || DLRL_SCNET_ROLLOUTS < 2 )); then
    echo "Global batch must divide across 8 DCUs and online rollout count must be at least 2" >&2
    exit 2
fi
data=${DLRL_SCNET_DATA:-$root/data/gsm8k-v61}
models=(intern-s1-mini intern-s2-preview glm47-flash gemma4-e2b-it qwen35-4b gpt-oss-20b)
devices=(4 8 4 2 2 8)
logs=$root/logs

if [[ $mode == --submit ]]; then
    : "${DLRL_SCNET_APPROVED_GEMMA_VARIANT:?confirm the V6.1 Gemma E2B checkpoint variant}"
    [[ $DLRL_SCNET_APPROVED_GEMMA_VARIANT == gemma-4-E2B-it ]]
    test -e "${DLRL_SCNET_IMAGE:-$root/images/vllm-das-0181.sif}"
    test -d "${DLRL_SCNET_DEPS:-$root/deps}"
    test -d "${DLRL_SCNET_DPO_DEPS:-$root/dpo-deps}"
    test -s "$data/train.parquet" && test -s "$data/dev.parquet"
    for model in "${models[@]}"; do
        test -s "$root/models/$model/config.json"
        test -s "$data/pairs/$model.jsonl"
    done
    mkdir -p "$logs"
fi
for i in "${!models[@]}"; do
    model=${models[i]}
    cards=${devices[i]}
    cmd=(sbatch --parsable --array=0-3%1 --job-name="v61-$model"
         --gres="dcu:Hygon:$cards" --cpus-per-task="$((cards * 12))"
         --time="$DLRL_SCNET_WALLTIME" --output="$logs/%x-%A_%a.log"
         "$here/worker.sbatch" "$model" "$data" "$DLRL_SCNET_STEPS"
         "$DLRL_SCNET_BATCH" "$DLRL_SCNET_ROLLOUTS" "$DLRL_SCNET_RESPONSE_TOKENS" "$cards")
    if [[ $mode == --submit ]]; then "${cmd[@]}"; else printf '%q ' "${cmd[@]}"; printf '\n'; fi
done
