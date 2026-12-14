#!/bin/bash
set -euo pipefail
cd "${DLRL_SCNET_ROOT:-$HOME/dlrl-bw1000}"
model=${1:?model}
algorithm=${2:?algorithm}
shift 2
case "$model" in
    gpt-oss-20b) memory=0.30 ;;
    glm47-flash) memory=0.37 ;;
    intern-s2-preview) memory=0.40 ;;
    *) exit 2 ;;
esac
case "$algorithm" in grpo|reinforce++|dapo|dpo) ;; *) exit 2 ;; esac
test -s "models/$model/.deployed"
export DLRL_SCNET_IMAGE="$PWD/images/vllm-das-021.sif"
export DLRL_SCNET_DEPS="$PWD/deps-gemma-021.B6qDJN"
export DLRL_SCNET_FSDP_PARAM_FILE="$PWD/scnet/fsdp2-guard/_fsdp_param.py"
export DLRL_SCNET_ALGORITHM="$algorithm"
export DLRL_SCNET_PAIRS="$PWD/inputs-v61/subset-two-v1/dpo-controlled-pairs.jsonl"
export APPTAINERENV_DLRL_SCNET_RAY_MINIMAL_DASHBOARD=1
export APPTAINERENV_RAY_DEFAULT_OBJECT_STORE_MAX_MEMORY_BYTES=2147483648
export APPTAINERENV_VLLM_HCU_USE_CUSTOM_OPS=0
if [[ $model == glm47-flash ]]; then
    export APPTAINERENV_VLLM_ROCM_USE_AITER=0 APPTAINERENV_VLLM_ROCM_USE_AITER_MOE=0
fi
export APPTAINERENV_TIKTOKEN_ENCODINGS_BASE="$PWD/inputs-v61/harmony"
export APPTAINERENV_DLRL_ASCEND_PAGEABLE_OFFLOAD=1
data="$PWD/inputs-v61/data/gsm8k-dlrl-short16-v1"
label=$algorithm
if [[ $label == reinforce++ ]]; then label=rpp; fi
cards=${BW16_ALLOCATED_CARDS:-8}
ranks=${BW16_ACTOR_RANKS:-8}
args=(--save-every 1 --fsdp-cpu-offload)
if [[ $algorithm == dpo ]]; then
    ranks=4
else
    args+=(--rollout-tp 4 --rollout-memory "$memory" --max-num-seqs 6)
    if [[ $model == intern-s2-preview ]]; then
        export DLRL_SCNET_PY_OVERLAY="$PWD/scnet/bw16-intern-vllm"
        args+=(--rollout-text-only)
    fi
    if [[ $algorithm == dapo ]]; then args+=(--dapo-inflight-batches 2); fi
fi

ledger=inputs-v61/bw16-remaining.tsv
probe=$(mktemp "${ledger}.write.XXXXXX")
trap 'rm -f -- "$probe"' EXIT
printf '%s\n' "write check" > "$probe"
exec 9>>"$ledger.lock"
flock -x 9
if [[ ${BW16_RETRY:-0} != 1 && -f $ledger ]]; then
    existing=$(awk -v m="$model" -v a="$algorithm" '$1 == m && $2 == a {id=$3} END {print id}' "$ledger")
    if [[ -n $existing ]]; then printf '%s\n' "$existing"; exit 0; fi
fi
dependency=()
if [[ -n ${BW16_AFTER:-} ]]; then
    [[ $BW16_AFTER =~ ^[0-9]+$ ]]
    dependency=(--dependency="afterok:$BW16_AFTER" --kill-on-invalid-dep=no)
fi
job=$(sbatch --parsable "${dependency[@]}" --job-name="bw16-$model-$label" \
    --gres="dcu:Hygon:$cards" --cpus-per-task="$((cards * 16))" --time=02:30:00 \
    --exclude=a02r3n11,a02r3n12,a02r4n19 --output=logs/%x-%j.log \
    scnet/worker-gemma-ple.sbatch "$model" "$data" 2 4 4 4096 "$ranks" "${args[@]}" "$@")
printf '%s\t%s\t%s\t%s\t%s\n' "$model" "$algorithm" "$job" "$cards" "$ranks" >> "$ledger"
printf '%s\n' "$job"
