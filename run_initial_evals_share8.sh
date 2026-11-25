#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=/mnt/shared-storage-user/gpfs1-agent-rl/jitao/ckpts/DLRL
hub=/mnt/shared-storage-gpfs2/gpfs2-shared-public/huggingface/hub
env_prefix=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/xtuner-gpu
export CUDA_HOME=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/applications/cuda/cuda-12.8
export PATH="$env_prefix/bin:$CUDA_HOME/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
"$env_prefix/bin/python" - <<'PY'
import torch
assert torch.cuda.device_count() == 8
assert all(torch.cuda.get_device_capability(i) == (9, 0) for i in range(8))
PY
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
test "${#devices[@]}" -eq 8
pids=()
names=()
for name in "$@"; do
  i=${#pids[@]}
  pair="${devices[2*i]},${devices[2*i+1]}"
  case "$name" in
    intern-s1-mini) family=intern; repo=models--internlm--Intern-S1-mini; rev=0f25c8f60f4190a18dd6620c94bdccedbebc208d ;;
    glm47-flash) family=glm; repo=models--zai-org--GLM-4.7-Flash; rev=7dd20894a642a0aa287e9827cb1a1f7f91386b67 ;;
    gpt-oss-20b) family=gpt-oss; repo=models--openai--gpt-oss-20b; rev=bbf09307421df45099c1e7dcbd64e3106ce5b403 ;;
    qwen-lcb) family=code; repo=models--Qwen--Qwen3.5-4B; rev=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a ;;
    *) exit 2 ;;
  esac
  model="$hub/$repo/snapshots/$rev"
  if [[ $family == code ]]; then
    target="$out/qwen35-4b/code/step0"
    mkdir -p "$target"
    CUDA_VISIBLE_DEVICES="$pair" "$env_prefix/bin/python" "$code/generate_code_share8.py" \
      --benchmark livecodebench --model "$model" --data "$code/data" --out "$target" \
      > "$target/lcb-share8.log" 2>&1 &
  else
    target="$out/$name/math/step0"
    mkdir -p "$target"
    CUDA_VISIBLE_DEVICES="$pair" "$code/run_math_eval.sh" --tensor-parallel-size 2 \
      --family "$family" --model "$model" --data "$code/data" --out "$target" \
      > "$target/share8.log" 2>&1 &
  fi
  pids+=("$!")
  names+=("$name")
done
failed=0
for i in "${!pids[@]}"; do
  if wait "${pids[i]}"; then
    printf '%s completed\n' "${names[i]}"
  else
    printf '%s failed\n' "${names[i]}" >&2
    failed=1
  fi
done
exit "$failed"
