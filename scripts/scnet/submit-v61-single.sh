#!/usr/bin/env bash
set -euo pipefail

root=${DLRL_SCNET_ROOT:-$HOME/dlrl-bw1000}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
inputs=$root/inputs-v61
data=$inputs/data/gsm8k-dlrl-short16-v1
pairs=$inputs/subset-two-v1/dpo-controlled-pairs.jsonl
ledger=$inputs/single-card.tsv
mode=${1:---dry-run}
shift || true
case "$mode" in --submit|--dry-run) ;; *) exit 2 ;; esac
if (( $# == 0 )); then
    set -- qwen35-4b gemma4-e2b-it intern-s1-mini glm47-flash gpt-oss-20b intern-s2-preview
fi
if [[ $mode == --submit ]]; then
    mkdir -p "$root/logs"
    exec 9>"$ledger.lock"
    flock -n 9
fi
previous=
if [[ -s $ledger ]]; then previous=$(awk 'END {print $3}' "$ledger"); fi

for model in "$@"; do
    case "$model" in
        qwen35-4b|gemma4-e2b-it) memory=0.22 ;;
        intern-s1-mini) memory=0.36 ;;
        glm47-flash|gpt-oss-20b|intern-s2-preview)
            printf '%s: pending a single-card memory and TP1 configuration\n' "$model" >&2
            continue ;;
        *) printf 'Unknown model: %s\n' "$model" >&2; exit 2 ;;
    esac
    if [[ $mode == --submit && ! -s "$root/models/$model/config.json" ]]; then
        printf '%s: missing checkpoint\n' "$model" >&2
        continue
    fi
    for algorithm in grpo 'reinforce++' dapo dpo; do
        if [[ -s $ledger ]] && awk -v model="$model" -v algorithm="$algorithm" \
            '$1 == model && $2 == algorithm {found=1} END {exit !found}' "$ledger"; then
            continue
        fi
        export DLRL_SCNET_ALGORITHM="$algorithm" DLRL_SCNET_PAIRS="$pairs"
        if [[ $mode == --submit ]]; then
            test -s "$data/train.parquet" && test -s "$data/dev.parquet"
            if [[ $algorithm == dpo ]]; then
                if [[ ! -d $root/dpo-deps || ! -s $pairs ]]; then
                    printf '%s %s: missing preference pairs or TRL\n' "$model" "$algorithm" >&2
                    continue
                fi
            fi
        fi
        dependency=()
        if [[ -n $previous ]]; then dependency=(--dependency="afterany:$previous"); fi
        node=(--exclude=a02r3n12)
        if [[ -n ${DLRL_SCNET_NODE:-} ]]; then node=(--nodelist="$DLRL_SCNET_NODE"); fi
        cmd=(sbatch --parsable "${dependency[@]}" "${node[@]}" --job-name="v61-1-$model-${algorithm//+/p}"
             --gres=dcu:Hygon:1 --cpus-per-task=16 --time="${DLRL_SCNET_WALLTIME:-02:00:00}"
             --output="$root/logs/%x-%j.log" "$here/worker.sbatch"
             "$model" "$data" 2 4 4 4096 1 --rollout-tp 1 --rollout-memory "$memory" --max-num-seqs 4)
        if [[ $mode == --submit ]]; then
            receipt=$("${cmd[@]}")
            previous=${receipt%%;*}
            [[ $previous =~ ^[0-9]+$ ]]
            printf '%s\t%s\t%s\n' "$model" "$algorithm" "$previous" | tee -a "$ledger"
        else
            printf '%q ' "DLRL_SCNET_ALGORITHM=$algorithm" "DLRL_SCNET_PAIRS=$pairs" "${cmd[@]}"
            printf '\n'
        fi
    done
done
