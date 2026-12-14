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
        case "$(command -v python3)" in
            */dlrl-slime-v032-cu129/bin/python3)
                export CUDA_HOME="$code/frameworks/envs/dlrl-slime-v032-cu129"
                test -x "$CUDA_HOME/bin/nvcc"
                vendor="$CUDA_HOME/lib/python3.12/site-packages/nvidia"
                export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CUDA_HOME/targets/x86_64-linux/lib:$vendor/cudnn/lib:$vendor/nccl/lib:$vendor/nvshmem/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
                export PYTHONPATH="$code/frameworks/slime-numpy23-overlay${PYTHONPATH:+:$PYTHONPATH}"
                export LD_LIBRARY_PATH="$code/frameworks/slime-conda-pkgs/libnpp-12.4.1.87-0/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
                ;;
        esac
        evaluator=(python3 "$code/eval_math_sglang.py" --tp "$tp")
        ;;
    ascend|hygon)
        python=${DLRL_PYTHON:-python3}
        if [[ "$backend" == ascend ]]; then
            device=npu
            memory=${DLRL_ASCEND_MEMORY:-0.55}
            graph=${DLRL_ASCEND_GRAPH:-0}
        else
            device=dcu
            memory=${DLRL_HYGON_MEMORY:-0.55}
            graph=${DLRL_HYGON_GRAPH:-0}
        fi
        evaluator=("$python" "$code/eval_math.py" --device "$device" --tensor-parallel-size "$tp"
            --benchmark GSM8K-test --memory-fraction "$memory")
        if [[ "$graph" != 1 ]]; then evaluator+=(--enforce-eager); fi
        if [[ "$backend" == hygon && -n ${DLRL_HYGON_ATTENTION_BACKEND:-} ]]; then
            evaluator+=(--attention-backend "$DLRL_HYGON_ATTENTION_BACKEND")
        fi
        ;;
    *) exit 2 ;;
esac
glm_backup=
if [[ "$family" == glm && "$backend" == vllm && -f "$code/prepare_glm_eval_checkpoint.py" ]]; then
    glm_backup="$trained.before-glm-eval"
    if [[ ! -e "$trained" && -d "$glm_backup" ]]; then mv -T -- "$glm_backup" "$trained"; fi
fi
test -s "$trained/config.json"
problems=$("$python" - "$subset" "$backend" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq

test = Path(sys.argv[1])
if sys.argv[2] in ("ascend", "hygon"):
    manifest = json.loads((test.parent / "manifest.json").read_text())
    checksum = hashlib.sha256()
    with test.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    if checksum.hexdigest() != manifest["sha256"][test.name]:
        raise ValueError("GSM8K test data differs from the frozen subset")
print(pq.ParquetFile(test).metadata.num_rows)
PY
)
n_samples=8
if [[ "$problems" == 16 ]]; then
    n_samples=1
    evaluator+=(--n-samples 1 --greedy --batch-size 16)
    "$python" - "$out" <<'PY'
import json
import sys
from pathlib import Path

for phase in ("initial", "trained"):
    summary = Path(sys.argv[1]) / phase / "summary.json"
    if summary.is_file():
        record = json.loads(summary.read_text())
        expected = {"n_samples": 1, "temperature": 0.0, "top_p": 1.0, "batch_size": 16}
        if any(record.get(key) != value for key, value in expected.items()):
            raise ValueError(f"Existing evaluation uses a different protocol: {summary}. Use a new output directory.")
PY
fi
if [[ ! -s "$out/initial/summary.json" ]]; then
    date -Iseconds > "$out/initial-started.txt"
    VLLM_PORT=45720 "${evaluator[@]}" --model "$initial" --tokenizer "$initial" --family "$family" \
        --data "$code/data" --gsm8k-subset "$subset" --out "$out/initial"
    date -Iseconds > "$out/initial-ended.txt"
fi
if [[ ! -s "$out/trained/summary.json" ]]; then
    if [[ -n "$glm_backup" ]]; then
        glm_eval_dir=$(mktemp -d "$trained.glm-eval.XXXXXXXX")
        trap 'rm -r -- "$glm_eval_dir"' EXIT
        converted=$("$python" "$code/prepare_glm_eval_checkpoint.py" "$trained" "$initial" "$glm_eval_dir")
        if [[ "$converted" == "$glm_eval_dir" ]]; then
            [[ ! -e "$glm_backup" ]]
            mv -T -- "$trained" "$glm_backup"
            if ! mv -T -- "$glm_eval_dir" "$trained"; then
                mv -T -- "$glm_backup" "$trained"
                exit 1
            fi
            trap - EXIT
        fi
    fi
    if [[ "$family" == gemma ]]; then
        for asset in processor_config.json tokenizer_config.json tokenizer.json chat_template.jinja; do
            cp -n -- "$initial/$asset" "$trained/$asset"
            test -s "$trained/$asset"
        done
    fi
    date -Iseconds > "$out/trained-started.txt"
    VLLM_PORT=45848 "${evaluator[@]}" --model "$trained" --tokenizer "$initial" --family "$family" \
        --data "$code/data" --gsm8k-subset "$subset" --out "$out/trained"
    date -Iseconds > "$out/trained-ended.txt"
fi
"$python" "$code/compare_gsm8k_subset.py" "$subset" "$out/initial" "$out/trained" "$out/comparison.json" \
    --n-samples "$n_samples"
if [[ -n "$glm_backup" && -d "$glm_backup" ]]; then rm -r -- "$glm_backup"; fi
