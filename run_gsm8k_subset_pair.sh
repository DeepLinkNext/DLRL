#!/usr/bin/env bash
set -euo pipefail
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
initial=${1:?pass the original snapshot}
trained=${2:?pass the final HF checkpoint}
out=${3:?pass the paired evaluation output directory}
family=${4:?pass the model family}
backend=${5:-vllm}
tp=${6:-1}
subset="${DLRL_SUBSET_DATA:-$code/data/gsm8k-dlrl-short-v1}/test.parquet"
test -s "$subset"
test -s "$initial/config.json"
test -s "$trained/config.json"
mkdir -p "$out"
exec 9>"$out/run.lock"
flock -n 9

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
python=/mnt/shared-storage-gpfs2/shared-storage-ailab-llmfudan-02/jitao/envs/xtuner-gpu/bin/python
case "$backend" in
    vllm)
        evaluator=(bash "$code/run_math_eval.sh" --tensor-parallel-size "$tp" --benchmark GSM8K-test)
        ;;
    sglang)
        export PYTHONPATH="$code/perf-deps/dlrl-math-verify-0.8.0${PYTHONPATH:+:$PYTHONPATH}"
        evaluator=(python3 "$code/eval_math_sglang.py" --tp "$tp")
        ;;
    ascend)
        python=${DLRL_PYTHON:-python3}
        evaluator=("$python" "$code/eval_math.py" --device npu --tensor-parallel-size "$tp"
            --benchmark GSM8K-test --memory-fraction "${DLRL_ASCEND_MEMORY:-0.55}")
        if [[ ${DLRL_ASCEND_GRAPH:-0} != 1 ]]; then evaluator+=(--enforce-eager); fi
        ;;
    *) exit 2 ;;
esac
if [[ "$backend" == ascend ]]; then
    "$python" - "$subset" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

test = Path(sys.argv[1])
manifest = json.loads((test.parent / "manifest.json").read_text())
with test.open("rb") as stream:
    actual = hashlib.file_digest(stream, "sha256").hexdigest()
if actual != manifest["sha256"][test.name]:
    raise ValueError("GSM8K test data differs from the frozen 64-question subset")
PY
fi
if [[ ! -s "$out/initial/summary.json" ]]; then
    VLLM_PORT=45720 "${evaluator[@]}" --model "$initial" --tokenizer "$initial" --family "$family" \
        --data "$code/data" --gsm8k-subset "$subset" --out "$out/initial"
fi
if [[ ! -s "$out/trained/summary.json" ]]; then
    VLLM_PORT=45848 "${evaluator[@]}" --model "$trained" --tokenizer "$initial" --family "$family" \
        --data "$code/data" --gsm8k-subset "$subset" --out "$out/trained"
fi
"$python" "$code/compare_gsm8k_subset.py" "$subset" "$out/initial" "$out/trained" "$out/comparison.json"
