#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
candidates=${1:?pass the generated output directory}
env=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/ldlm
image=sha256:8ab6c9ffd56319c0eb3b72b0077a7a4a8f874cc9cce1bcd9690539727f3ce96b
fixture="$code/data/livecodebench-v6-tail.jsonl"
test "$(wc -c < "$fixture")" -eq 134303240
test "$(wc -l < "$candidates/livecodebench-v6-tail.jsonl")" -eq 175
temp=$(mktemp "$candidates/.lcb.XXXXXXXX")
docker run --rm --pull=never --network=none --read-only --cap-drop=ALL \
  --security-opt=no-new-privileges --user=65534:65534 --pids-limit=128 --memory=4g --cpus=4 \
  --tmpfs /tmp:rw,noexec,nosuid,size=768m --workdir /tmp -e HOME=/tmp -e PYTHONPATH=/lcb \
  --mount "type=bind,src=$env,dst=$env,readonly" \
  --mount "type=bind,src=$code/third_party/lcb,dst=/lcb,readonly" \
  --mount "type=bind,src=$code/grade_livecodebench.py,dst=/grade.py,readonly" \
  --mount "type=bind,src=$fixture,dst=/fixture.jsonl,readonly" \
  --mount "type=bind,src=$candidates/livecodebench-v6-tail.jsonl,dst=/generated.jsonl,readonly" \
  --entrypoint "$env/bin/python" "$image" /grade.py 2>&1 | tee "$temp"
sed -n 's/^DLRL_LCB_RESULT //p' "$temp" > "$candidates/livecodebench.summary.json.tmp"
test -s "$candidates/livecodebench.summary.json.tmp"
mv "$candidates/livecodebench.summary.json.tmp" "$candidates/livecodebench.summary.json"
mv "$temp" "$candidates/livecodebench.grade.log"
