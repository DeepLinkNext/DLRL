#!/usr/bin/env bash
set -euo pipefail

stage=$1 base=$2 shards=$3 out=$4
frameworks="$stage/frameworks"
tool="$frameworks/nemo-rl-v0.8.0/3rdparty/Automodel-workspace/Automodel/tools/offline_hf_consolidation.py"
python="$frameworks/envs/dlrl-nemo-rl-v080/actors/nemo_rl.models.policy.workers.automodel_policy_worker.AutomodelPolicyWorker/bin/python"
verify="$(dirname -- "${BASH_SOURCE[0]}")/verify_recovered_weights.py"
target="$shards/consolidated"
test -s "$shards/.hf_metadata/fqn_to_file_index_mapping.json"
compgen -G "$shards/shard-*.safetensors" >/dev/null
exec 9>"$shards/.consolidate.lock"
flock 9
if [[ -s "$target/model.safetensors.index.json" ]] \
    && python3 "$verify" consolidated "$target" "$shards"; then
    exit 0
fi
export_path=$(mktemp -d "$out/consolidation.XXXXXXXX")
trap 'if [[ -d "$export_path" ]]; then rm -r -- "$export_path"; fi' EXIT
date -Iseconds > "$out/export-started.txt"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 "$python" -m torch.distributed.run --standalone --nproc-per-node=1 "$tool" \
    --backend gloo --num-threads 4 --model-name "$base" \
    --input-dir "$shards" --output-dir "$export_path" 2>&1 | tee "$out/recovery-export.log"
python3 "$verify" consolidated "$export_path" "$shards" | tee -a "$out/recovery-export.log"
if [[ -d "$target" ]]; then
    previous=$(mktemp -d "$shards/.previous-consolidation.XXXXXXXX")
    mv -T -- "$target" "$previous/consolidated"
fi
mv -T -- "$export_path" "$target"
date -Iseconds > "$out/export-ended.txt"
