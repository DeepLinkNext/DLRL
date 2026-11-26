#!/usr/bin/env bash
set -Eeuo pipefail
trap 'printf "DLRL worker failed at line %s: %s\n" "$LINENO" "$BASH_COMMAND" >&2' ERR

action=$1
stage=$2
model=$3
algorithm=$4
out=$5
project=$(dirname "$stage")
hub=/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub
eval_backend=vllm
eval_tp=1
case "$model" in
    qwen35-4b)
        checkpoint="$hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
        family=qwen ;;
    intern-s1-mini)
        checkpoint="$hub/models--internlm--Intern-S1-mini/snapshots/0f25c8f60f4190a18dd6620c94bdccedbebc208d"
        family=intern ;;
    intern-s2-preview)
        checkpoint="$hub/models--internlm--Intern-S2-Preview/snapshots/4f57cab513689b089019fce4ad24e26520df183c"
        family=intern
        eval_backend=sglang; eval_tp=2 ;;
    gemma4-e2b-it)
        checkpoint="$project/models/gemma-4-E2B-it-4adf1574"
        family=gemma ;;
    gpt-oss-20b)
        checkpoint="$project/models/gpt-oss-20b-bbf09307-bf16"
        family=gpt-oss; eval_tp=2 ;;
    glm47-flash)
        checkpoint="$hub/models--zai-org--GLM-4.7-Flash/snapshots/7dd20894a642a0aa287e9827cb1a1f7f91386b67"
        family=glm; eval_tp=2 ;;
    *) echo "Unknown model: $model" >&2; exit 2 ;;
esac
case "$algorithm" in
    GRPO|REINFORCEpp|DAPO|DPO) ;;
    *) echo "Unknown algorithm: $algorithm" >&2; exit 2 ;;
esac

nemo_env="$stage/frameworks/envs/dlrl-nemo-rl-v080"
slime_env="$stage/frameworks/envs/dlrl-slime-v032-cu129"
export DLRL_RECORD_TRAIN_CE=1
export DLRL_SUBSET_DATA="$stage/data/gsm8k-dlrl-short16-v1"
export TIKTOKEN_ENCODINGS_BASE="$project/subset-v1/harmony"
gpus=8
overlay="$stage/verl-overlay-ce-v1"
if [[ "$algorithm" == DPO ]]; then
    framework=nemo
    gpus=4
    trainer="$stage/run_nemo_math_dpo_smoke.sh"
    overlay="$stage/nemo-overlay-ce-v1"
    test -s "$stage/dpo-controlled-pairs.jsonl"
    test -x "$nemo_env/driver/bin/python"
elif [[ "$model" == intern-s2-preview ]]; then
    framework=slime
    trainer="$stage/run_slime_intern_s2_r2.sh"
    overlay="$stage/slime-intern-s2-overlay-ce-v1"
    reference="$(dirname "$(dirname "$(dirname "$out")")")/intern-s2-preview/math/gsm8k-short-v1-grpo/reference"
    test -s "$reference/latest_checkpointed_iteration.txt"
    test -e "$stage/slime-cuda-lib/libcudart.so"
    test -s "$DLRL_SUBSET_DATA/train.slime.jsonl"
elif [[ "$algorithm" == DAPO || "$model" == gemma4-e2b-it ]]; then
    framework=nemo
    trainer="$stage/run_nemo_online_v2.sh"
    overlay="$stage/nemo-overlay-ce-v1"
    recipe="$stage/nemo-online.yaml"
    if [[ "$model" == gemma4-e2b-it ]]; then recipe="$stage/nemo-gemma-online.yaml"; fi
    test -s "$recipe"
    test -x "$nemo_env/driver/bin/python"
else
    framework=verl
    trainer="$stage/run_math_variant_share8.sh"
    if [[ "$model" == gpt-oss-20b ]]; then trainer="$stage/run_math_variant_moe_r4.sh"; fi
    if [[ "$model" == glm47-flash ]]; then
        trainer="$stage/run_math_variant_moe.sh"
        overlay="$stage/verl-overlay-ce-v1-glm"
    fi
fi
test -s "$checkpoint/config.json"
compgen -G "$checkpoint/*.safetensors" >/dev/null
test -s "$trainer"
test -s "$overlay/record_training_ce.py"
test -s "$stage/run_gsm8k_subset_pair.sh"
for split in train dev test; do test -s "$DLRL_SUBSET_DATA/$split.parquet"; done
test -s "$DLRL_SUBSET_DATA/manifest.json"
if [[ "$eval_backend" == sglang ]]; then
    test -x "$slime_env/bin/python3"
    test -x "$slime_env/bin/nvcc"
fi

if [[ "$action" == check ]]; then
    printf '%s + %s via %s on %s×H200\nCheckpoint: %s\nTrainer: %s\n' \
        "$model" "$algorithm" "$framework" "$gpus" "$checkpoint" "$trainer"
    exit 0
fi
[[ "$action" == run ]]
gpu_names=$(nvidia-smi --query-gpu=name --format=csv,noheader)
if [[ -z "$gpu_names" ]] || printf '%s\n' "$gpu_names" | grep -qv H200; then
    printf 'Expected an H200 node; found: %s\n' "$gpu_names" >&2
    exit 1
fi
mkdir -p "$out"
exec > >(tee -a "$out/worker.log") 2>&1
date -Iseconds > "$out/started-at.txt"
estimator=grpo
if [[ "$algorithm" == REINFORCEpp ]]; then estimator=reinforce_plus_plus_baseline; fi
policy="$out/final"

if [[ "$algorithm" == DPO ]]; then
    export DLRL_NEMO_OVERLAY="$overlay" DLRL_CE_TARGET_SCOPE=chosen_response
    export DLRL_DPO_STEPS=2 DLRL_DPO_MAX_LENGTH=4096 DLRL_DPO_SAVE_FINAL=1
    bash "$trainer" "$checkpoint" "$stage/dpo-controlled-pairs.jsonl" "$out"
elif [[ "$framework" == nemo ]]; then
    export DLRL_NEMO_OVERLAY="$overlay" DLRL_NEMO_ONLINE_CONFIG="$recipe"
    export DLRL_GSM8K_SUBSET="$DLRL_SUBSET_DATA"
    overrides=(
        grpo.max_num_steps=2 grpo.val_period=2 grpo.val_at_end=true grpo.val_at_start=false
        grpo.max_val_samples=8 grpo.val_batch_size=8 env.math.math_verify_impl=hf_math_verify
        policy.generation.temperature=0.7 "policy.generation.vllm_cfg.tensor_parallel_size=$eval_tp"
        checkpointing.enabled=true "checkpointing.checkpoint_dir=$out/checkpoints"
        checkpointing.keep_top_k=1 checkpointing.save_period=2 policy.automodel_cfg.checkpoint.save_consolidated=final
    )
    if [[ "$algorithm" == DAPO ]]; then
        overrides+=(grpo.batch_multiplier=2)
        case "$model" in
            gemma4-e2b-it|gpt-oss-20b|glm47-flash)
                overrides+=(grpo.num_prompts_per_step=8 policy.train_global_batch_size=64) ;;
            qwen35-4b) overrides+=(policy.generation.vllm_cfg.refit_with_reload_api=true) ;;
            intern-s1-mini) overrides+=(+policy.generation.vllm_kwargs.language_model_only=true) ;;
        esac
        case "$model" in
            gpt-oss-20b|glm47-flash)
                overrides+=('+policy.automodel_cfg.automodel_kwargs.backend={_target_:nemo_automodel.components.models.common.utils.BackendConfig,dispatcher:torch}') ;;
        esac
    else
        overrides+=(grpo.batch_multiplier=1 grpo.use_dynamic_sampling=false grpo.reward_shaping.enabled=false
            grpo.reward_scaling.enabled=false loss_fn.use_importance_sampling_correction=false
            loss_fn.truncated_importance_sampling_type=null loss_fn.truncated_importance_sampling_ratio=null
            loss_fn.ratio_clip_max=0.2)
        if [[ "$algorithm" == REINFORCEpp ]]; then
            overrides+=(grpo.adv_estimator.name=reinforce_plus_plus grpo.adv_estimator.minus_baseline=true)
        fi
    fi
    bash "$trainer" "$checkpoint" "$out" "${overrides[@]}"
elif [[ "$framework" == slime ]]; then
    export DLRL_SLIME_SOURCE="$overlay" DLRL_SLIME_CUDA_LIB="$stage/slime-cuda-lib"
    export DLRL_SLIME_TRAIN_OVERLAY="$stage/frameworks/slime-numpy1-arrow20-overlay"
    export DLRL_SLIME_REF="$reference" DLRL_SLIME_TRAIN_DATA="$DLRL_SUBSET_DATA/train.slime.jsonl"
    export DLRL_SLIME_ROLLOUTS=2 DLRL_SLIME_SAVE_FINAL=1 DLRL_SLIME_ESTIMATOR="$estimator" DLRL_SLIME_BATCH=64
    export DLRL_TRAIN_LOGITS_DIR="$out/training-logits"
    if [[ "$algorithm" == DAPO ]]; then export DLRL_SLIME_BATCH=32 DLRL_SLIME_DAPO=1; fi
    bash "$trainer" "$checkpoint" "$out"
else
    export DLRL_VERL_OVERLAY="$overlay" DLRL_MATH_STEPS=2 DLRL_MATH_BATCH=64 DLRL_MATH_MINI_BATCH=64
    export DLRL_MATH_TRAIN_DATA="$DLRL_SUBSET_DATA/train.parquet" DLRL_MATH_DEV_DATA="$DLRL_SUBSET_DATA/dev.parquet"
    export DLRL_VAL_BEFORE_TRAIN=false DLRL_TRAIN_TEST_FREQ=-1 DLRL_EXPORT_ONLY=1
    case "$model" in
        gpt-oss-20b) export DLRL_ROLLOUT_TP=1 DLRL_ROLLOUT_MEMORY=0.50 ;;
        glm47-flash) export DLRL_ROLLOUT_TP=1 DLRL_ROLLOUT_MEMORY=0.60 ;;
    esac
    bash "$trainer" "$checkpoint" "$out" "$family" "$estimator"
fi

for step in 1 2; do
    test -s "$out/training-ce/step-$step.json"
    if [[ "$framework" == slime ]]; then
        for rank in 0 1; do test -s "$out/training-logits/step-$step-tp$rank.pt"; done
    else
        test -s "$out/training-logits/step-$step.pt"
    fi
done
if [[ "$framework" == nemo ]]; then
    policy="$out/checkpoints/step_2/policy/weights/model/consolidated"
fi
test -s "$policy/config.json"
compgen -G "$policy/*.safetensors" >/dev/null

if [[ "$eval_backend" == sglang ]]; then
    vendor="$slime_env/lib/python3.12/site-packages/nvidia"
    export CUDA_HOME="$slime_env" PATH="$slime_env/bin:$PATH"
    export CPATH="$vendor/curand/include:$vendor/cublas/include${CPATH:+:$CPATH}"
    export LD_LIBRARY_PATH="$stage/slime-cuda-lib:$vendor/cuda_runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export LIBRARY_PATH="$stage/slime-cuda-lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi
IFS=, read -r -a devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
(( ${#devices[@]} >= eval_tp ))
CUDA_VISIBLE_DEVICES="$(IFS=,; echo "${devices[*]:0:eval_tp}")" \
    bash "$stage/run_gsm8k_subset_pair.sh" "$checkpoint" "$policy" "$out/gsm8k-subset-v1" "$family" "$eval_backend" "$eval_tp"
test -s "$out/gsm8k-subset-v1/comparison.json"
if [[ "$framework" == nemo ]]; then
    mv -- "$policy" "$out/final"
    rm -r -- "$out/checkpoints"
elif [[ -d "$out/resume" ]]; then
    rm -r -- "$out/resume"
fi
date -Iseconds > "$out/experiment.complete"
