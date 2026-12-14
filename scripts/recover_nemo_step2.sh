#!/usr/bin/env bash
set -euo pipefail

action=$1 stage=$2 base=$3 out=$4
source_run=$(cat "$out/recovery-source.txt")
step="$source_run/checkpoints/tmp_step_2"
model="$step/policy/weights/model"
frameworks="$(dirname "$stage")/frameworks"
automodel="$frameworks/nemo-rl-v0.8.0/3rdparty/Automodel-workspace/Automodel"
policy_env="$frameworks/envs/dlrl-nemo-rl-v080/actors/nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker"
python="$policy_env/bin/python"
tool="$automodel/tools/offline_hf_consolidation.py"
test -x "$python"
test -s "$tool"
for n in 1 2; do
    test -s "$source_run/training-ce/step-$n.json"
    test -s "$source_run/training-logits/step-$n.pt"
done
test -s "$source_run/trainer.log"
test -s "$model/.hf_metadata/fqn_to_dtype_mapping.json"
if [[ "$action" == check ]]; then
    python3 "$out/eval/verify_recovered_weights.py" source "$step"
    exit 0
fi
[[ "$action" == run ]]

cp -a -- "$source_run/trainer.log" "$source_run/training-ce" "$source_run/training-logits" "$out/"
cp -- "$step/training_info.json" "$out/recovery-training-info.json"
if [[ -s "$source_run/recipe.yaml" ]]; then cp -- "$source_run/recipe.yaml" "$out/recipe.yaml"; fi
if [[ -s "$source_run/recipe.txt" ]]; then cp -- "$source_run/recipe.txt" "$out/source-training-recipe.txt"; fi
work=$(mktemp -d "$out/recovery.XXXXXXXX")
mkdir "$work/input"
cp -a -- "$model/.hf_metadata" "$work/input/"
ln -s -- "$model"/shard-*.safetensors "$work/input/"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
"$python" -m torch.distributed.run --standalone --nproc-per-node=1 "$tool" \
    --backend gloo --num-threads 4 --model-name "$base" \
    --input-dir "$work/input" --output-dir "$work/export" 2>&1 | tee "$out/recovery-export.log"
for asset in chat_template.jinja generation_config.json tokenizer.json tokenizer_config.json; do
    cp -- "$base/$asset" "$work/export/$asset"
done
python3 "$out/eval/verify_recovered_weights.py" export "$work/export" "$base" \
    | tee "$out/recovery-verification.log"
mv -T -- "$work/export" "$out/final"
rm -r -- "$work/input"
rmdir -- "$work"
