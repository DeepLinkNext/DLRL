#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
candidates=${1:?pass the generated output directory}
env=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/ldlm
source=/mnt/shared-storage-user/jitao/code/prefill-is-all-you-need-yfgao/evalplus
image=sha256:8ab6c9ffd56319c0eb3b72b0077a7a4a8f874cc9cce1bcd9690539727f3ce96b
suite=${2:-}
case "$suite" in
  humanevalplus|mbppplus) test -s "$candidates/$suite.jsonl"; output="$suite.summary" ;;
  "") test -s "$candidates/humanevalplus.jsonl"; test -s "$candidates/mbppplus.jsonl"; output=summary ;;
  *) exit 2 ;;
esac
test -r "$code/data/HumanEvalPlus-v0.1.10.jsonl.gz"
test -r "$code/data/MbppPlus-v0.2.0.jsonl.gz"
temp=$(mktemp "$candidates/.grade.XXXXXXXX")
docker run --rm --pull=never --network=none --read-only --cap-drop=ALL \
  --security-opt=no-new-privileges --user=65534:65534 --pids-limit=128 --memory=8g --cpus=4 \
  --tmpfs /tmp:rw,noexec,nosuid,size=768m --workdir /tmp -e HOME=/tmp -e XDG_CACHE_HOME=/tmp/.cache \
  --mount "type=bind,src=$env,dst=$env,readonly" \
  --mount "type=bind,src=$source,dst=$source,readonly" \
  --mount "type=bind,src=$code/grade_evalplus.py,dst=/grade.py,readonly" \
  --mount "type=bind,src=$code/data,dst=/fixtures,readonly" \
  --mount "type=bind,src=$candidates,dst=/candidates,readonly" \
  --entrypoint "$env/bin/python" "$image" /grade.py ${suite:+"$suite"} 2>&1 | tee "$temp"
sed -n 's/^DLRL_EVALPLUS_RESULT //p' "$temp" > "$candidates/$output.json.tmp"
test -s "$candidates/$output.json.tmp"
mv "$candidates/$output.json.tmp" "$candidates/$output.json"
mv "$temp" "$candidates/$output.log"
