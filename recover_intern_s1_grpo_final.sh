#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
model=${1:?pass the exact starting HF snapshot}
run=${2:?pass the completed Intern-S1-mini training run}
step=${3:-120}
[[ "$step" =~ ^[1-9][0-9]*$ ]]
prefix=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao
env="$prefix/envs/xtuner-gpu"
export CUDA_HOME="$prefix/applications/cuda/cuda-12.8"
export PATH="$env/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/sunzhichao/code/Vision-OPD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
test -f "$run/training.done"
exec 9>"$run/run.lock"
flock -n 9

if [[ ! -d "$run/final" ]]; then
  test "$(cat "$run/resume/latest_checkpointed_iteration.txt")" = "$step"
  actor="$run/resume/global_step_$step/actor"
  tmp=$(mktemp -d "$run/recover-export.XXXXXXXX")
  mkdir -p "$tmp/actor/huggingface" "$tmp/final"
  "$env/bin/python" - "$model" "$actor" "$tmp" <<'PY'
import json
import shutil
import sys
from pathlib import Path

model, actor, tmp = map(Path, sys.argv[1:])
view = tmp / "actor"
hf = view / "huggingface"
for p in sorted(actor.glob("model_world_size_8_rank_*.pt")):
    (view / p.name).symlink_to(p)
assert len(list(view.glob("model_world_size_8_rank_*.pt"))) == 8
fsdp_config = actor / "fsdp_config.json"
if fsdp_config.is_file():
    (view / fsdp_config.name).symlink_to(fsdp_config)
for p in (actor / "huggingface").iterdir():
    if p.is_file() and p.suffix != ".py":
        shutil.copyfile(p, hf / p.name)
for p in model.glob("*.py"):
    shutil.copyfile(p, hf / p.name)

config_path = hf / "config.json"
trained_config = json.loads(config_path.read_text())
base_config = json.loads((model / "config.json").read_text())
assert trained_config["architectures"] == base_config["architectures"] == ["InternS1ForConditionalGeneration"]
assert base_config["auto_map"]["AutoModelForCausalLM"] == "modeling_interns1.InternS1ForConditionalGeneration"
trained_config["auto_map"] = base_config["auto_map"]
config_path.write_text(json.dumps(trained_config, indent=2) + "\n")
PY
  "$env/bin/python" -m verl.model_merger merge --backend fsdp --trust-remote-code \
    --local_dir "$tmp/actor" --target_dir "$tmp/final"
  test -s "$tmp/final/model.safetensors"
  cp -- "$model"/*.py "$tmp/final/"
  mv -T "$tmp/final" "$run/final"
fi

if [[ ${DLRL_EXPORT_ONLY:-0} == 1 ]]; then
  exit 0
fi

if [[ ! -s "$run/final_eval/summary.json" ]]; then
  "$code/run_math_eval.sh" --family intern --model "$run/final" --tokenizer "$model" \
    --data "$code/data" --out "$run/final_eval"
fi
test -s "$run/final/model.safetensors"
test -s "$run/final_eval/summary.json"
if [[ -d "$run/resume" ]]; then rm -r -- "$run/resume"; fi
touch "$run/complete.done"
